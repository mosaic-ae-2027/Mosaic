"""Read-only, continuation-scoped CMM state stamps for AME decision epochs.

The snapshot is evaluated at an SGLang scheduler safe point.  It joins global
allocator/queue accounting with session ownership metadata, but never changes
admission, cache topology, or a memory budget.  Per-session shared-token fields
are diagnostic and deliberately non-additive; component counters remain the
physical accounting authority.
"""

from __future__ import annotations

import gc
import hashlib
import json
import logging
import math
import mmap
import os
import queue
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from kvcached.cli.utils import get_ipc_name, get_kv_cache_limit
from kvcached.integration.sglang.ame_budget_terminal import (
    AMEBudgetTerminalError,
    read_budget_terminal,
)
from kvcached.integration.sglang.ame_semantic_retention import (
    semantic_only_locked_token_blocks,
)
from kvcached.integration.sglang.session_admission_controller import (
    admission_capacity_pressure,
    admission_capacity_relief_frontier,
    admission_reclaim_intent,
)
from kvcached.integration.sglang.shrink_planner import ShrinkReclaimPreview
from kvcached.utils import SHM_DIR

logger = logging.getLogger("kvcached")


STAMP_SCHEMA = "ame.kvcached-cmm-state-stamp.v1"
PHYSICAL_SCHEMA = "ame.kvcached-cmm-physical-state.v1"
_TRACKER_ATTR = "_kvcached_ame_cmm_state_stamp_tracker"
_ADMISSION_STATE_ATTR = "_kvcached_admission_state"
_PAUSED_SESSIONS_ATTR = "_kvcached_admission_paused"
_STATUS_NAMES = {0: "IDLE", 1: "ACTIVE", 2: "PAUSED"}
REQUEST_SCHEMA = "ame.kvcached-cmm-state-request.v1"
TERMINAL_SCHEMA = "ame.kvcached-cmm-state-terminal.v1"
_ADMISSION_SAFETY_MARGIN_ENV = "KVCACHED_AME_ADMISSION_SAFETY_MARGIN_TOKENS"
_MAX_SHRINK_PREVIEWS_ENV = "KVCACHED_AME_MAX_SHRINK_PREVIEWS_PER_STAMP"
_MATERIALIZE_PROFILE_ATTR = "_kvcached_ame_materialize_profile"


def _materialize_profile_enabled() -> bool:
    return os.getenv("KVCACHED_AME_MATERIALIZE_PROFILE", "0").strip() in (
        "1", "true", "yes", "on",
    )


class _MaterializeProfile:
    """Phased wall-clock profile for one materialize_cmm_physical_state call."""

    __slots__ = (
        "_marks", "_gc_gen2_before", "_gc_gen2_after",
        "_gc_was_enabled", "_gc_frozen",
    )

    def __init__(self) -> None:
        self._marks: list[tuple[str, int]] = []
        self._gc_gen2_before = 0
        self._gc_gen2_after = 0
        self._gc_was_enabled = False
        self._gc_frozen = False

    def start(self) -> None:
        stats = gc.get_stats()
        self._gc_gen2_before = stats[2]["collections"] if len(stats) > 2 else 0
        self._gc_was_enabled = gc.isenabled()
        self._mark("start")

    def mark(self, label: str) -> None:
        self._mark(label)

    def _mark(self, label: str) -> None:
        self._marks.append((label, time.monotonic_ns()))

    def finish(self) -> dict[str, Any]:
        self._mark("finish")
        stats = gc.get_stats()
        self._gc_gen2_after = stats[2]["collections"] if len(stats) > 2 else 0
        phases: dict[str, int] = {}
        for i in range(1, len(self._marks)):
            prev_label, prev_ns = self._marks[i - 1]
            cur_label, cur_ns = self._marks[i]
            phases[f"{prev_label}_to_{cur_label}_ns"] = cur_ns - prev_ns
        total_ns = self._marks[-1][1] - self._marks[0][1]
        return {
            "total_ns": total_ns,
            "total_ms": total_ns / 1e6,
            "phases": phases,
            "gc_gen2_collections_during": (
                self._gc_gen2_after - self._gc_gen2_before
            ),
            "gc_enabled": self._gc_was_enabled,
            "gc_counts_at_start": list(gc.get_count()),
        }


_NOOP_PROFILE = None
_REQUEST_SCAN_STATE_ATTR = "_kvcached_ame_state_stamp_request_scan_state"
_TERMINAL_WRITER_ATTR = "_kvcached_ame_state_stamp_terminal_writer"
_CONTROL_HOOK_STATS_ATTR = "_kvcached_ame_control_hook_stats"
_NOTIFICATION_BYTES = 64
_NOTIFICATION_CHANNELS: dict[str, mmap.mmap] = {}
_NOTIFICATION_CHANNELS_LOCK = threading.Lock()
_JOURNAL_DIR_CACHE: tuple[str, Path] | None = None
_JOURNAL_DIR_CACHE_LOCK = threading.Lock()


class AMECMMStateStampError(ValueError):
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
        raise AMECMMStateStampError("state stamp must be finite canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _state_stamp_digest(value: Mapping[str, Any]) -> str:
    """Bind one stamp without serializing its physical state twice.

    The physical-state digest already binds that complete nested snapshot.
    Readers recompute it before accepting a terminal, moving the redundant
    integrity work off the inference scheduler.
    """

    body = {
        key: item
        for key, item in value.items()
        if key
        not in {
            "state_stamp_digest",
            "physical_state",
            "candidate_shrink_previews",
            "materialize_profile",
        }
    }
    body["candidate_shrink_previews_digest"] = _digest(
        value.get("candidate_shrink_previews", ())
    )
    return _digest(body)


def _terminal_digest(value: Mapping[str, Any]) -> str:
    """Bind a terminal through its already-bound state stamp."""

    body = {
        key: item
        for key, item in value.items()
        if key not in {"terminal_digest", "state_stamp"}
    }
    stamp = value.get("state_stamp")
    body["state_stamp_digest"] = (
        stamp.get("state_stamp_digest") if isinstance(stamp, Mapping) else None
    )
    return _digest(body)


def _physical_state_digest(value: Mapping[str, Any]) -> str:
    return _digest(
        {key: item for key, item in value.items() if key != "physical_state_digest"}
    )


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AMECMMStateStampError(f"{name} must be a nonempty string")
    return value


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise AMECMMStateStampError(f"{name} must be a positive integer")
    return value


def _safe_int_call(value: Any, method: str) -> int | None:
    fn = getattr(value, method, None)
    if not callable(fn):
        return None
    try:
        result = fn()
        return None if result is None else int(result)
    except Exception:
        return None


def _logical_available_blocks(allocator: Any) -> int | None:
    """Observe budget-local capacity without a CUDA physical-memory query."""

    logical = getattr(allocator, "logical_available_size", None)
    if callable(logical):
        try:
            return int(logical())
        except Exception:
            return None
    return _safe_int_call(allocator, "available_size")


def _nonnegative_env_int(name: str, default: int = 0) -> int:
    try:
        value = int(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value >= 0 else default


def _bounded_shrink_preview_targets(
    targets: tuple[int, ...], source_budget_bytes: int | None
) -> set[int] | None:
    """Choose a bounded, scale-spanning set of synchronous shrink previews.

    A zero limit preserves the exhaustive protocol used by offline tools and
    tests.  A positive limit bounds work performed on the scheduler thread.
    The nearest target preserves fine-grained control while the farthest one
    preserves a large-step escape under severe imbalance; intermediate slots
    are spread uniformly across the ordered shrink domain.
    """

    limit = _nonnegative_env_int(_MAX_SHRINK_PREVIEWS_ENV, 0)
    if limit <= 0 or source_budget_bytes is None:
        return None
    shrink_targets = sorted(
        {int(target) for target in targets if int(target) < source_budget_bytes},
        reverse=True,
    )
    if len(shrink_targets) <= limit:
        return set(shrink_targets)
    if limit == 1:
        return {shrink_targets[0]}
    last = len(shrink_targets) - 1
    indices = {
        round(slot * last / (limit - 1))
        for slot in range(limit)
    }
    return {shrink_targets[index] for index in indices}


def _length(value: Any) -> int:
    if value is None:
        return 0
    try:
        return max(0, int(len(value)))
    except Exception:
        return 0


def _requests(value: Any) -> list[Any]:
    return list(getattr(value, "reqs", []) or []) if value is not None else []


def _request_tokens(req: Any) -> int:
    for name in ("origin_input_ids", "fill_ids", "input_ids"):
        value = getattr(req, name, None)
        if value is not None:
            size = _length(value)
            if size:
                return size
    for name in ("input_token_len", "input_len", "prompt_tokens"):
        value = getattr(req, name, None)
        if value is not None:
            try:
                return max(0, int(value))
            except (TypeError, ValueError):
                pass
    return 0


def _generation_bound(req: Any) -> int:
    sampling = getattr(req, "sampling_params", None)
    value = getattr(sampling, "max_new_tokens", 0)
    try:
        return max(0, int(value or 0))
    except (TypeError, ValueError):
        return 0


def _remaining_generation_bound(req: Any) -> int:
    maximum = _generation_bound(req)
    generated = _length(getattr(req, "output_ids", None))
    try:
        clip = max(
            0,
            int(os.getenv("SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION", "4096")),
        )
    except (TypeError, ValueError):
        clip = 4096
    return min(max(0, maximum - generated), clip)


def _next_admission_extents(req: Any, page_size: int) -> tuple[int, int]:
    """Return prefix and future-growth reservations owned by the CMM."""

    try:
        extend = max(0, int(getattr(req, "extend_input_len", 0) or 0))
    except (TypeError, ValueError):
        extend = 0
    if extend <= 0:
        extend = _request_tokens(req)
    page_size = max(1, int(page_size or 1))
    aligned_extend = ((extend + page_size - 1) // page_size) * page_size
    return aligned_extend, _remaining_generation_bound(req)


def _next_admission_demand(req: Any, page_size: int) -> int:
    """Return the CMM-private incremental reservation for one queued request.

    ``extend_input_len`` already reflects native prefix matching, while the
    bounded output allowance mirrors SGLang's admission reservation.  This
    value is consumed only by the CMM factor compiler; GMM receives the
    resulting byte reserve/floor and never sees request or KV semantics.
    """

    prompt, growth = _next_admission_extents(req, page_size)
    return prompt + growth


def _request_row(
    req: Any, *, waiting: bool, paused: set[str], page_size: int = 1
) -> dict[str, Any]:
    session_id = str(getattr(req, "session_id", "") or "")
    result = getattr(req, "_kvcached_ame_last_admission_result", None)
    if result is None:
        if waiting and session_id in paused:
            result = "CMM_SESSION_PAUSED"
        elif waiting:
            result = "WAITING_QUEUE_UNCLASSIFIED"
        else:
            result = "RUNNING"
    context = getattr(req, "_kvcached_ame_context", None)
    prompt_demand, growth_demand = _next_admission_extents(req, page_size)
    return {
        "resource_scope_id": session_id or None,
        "request_id": str(getattr(req, "rid", "") or "") or None,
        "root_id": None if not isinstance(context, Mapping) else context.get("root_id"),
        "continuation_id": (
            None if not isinstance(context, Mapping) else context.get("continuation_id")
        ),
        "input_tokens": _request_tokens(req),
        "requested_generation_bound_tokens": _generation_bound(req),
        "remaining_generation_bound_tokens": growth_demand,
        "admission_prompt_demand_tokens": prompt_demand if waiting else 0,
        "admission_demand_tokens": (
            prompt_demand + growth_demand if waiting else 0
        ),
        "admission_result": str(getattr(result, "name", result)),
    }


def _native_waiting_capacity_relief_frontier(
    scheduler: Any,
    physical_state: Mapping[str, Any],
    *,
    maximum_points: int = 8,
) -> dict[str, Any]:
    """Compile native token-pressure into an anonymous growth frontier.

    SGLang sets ``batch_is_full`` after ``PrefillAdder`` stops on its native
    token guard. At that point the CMM can conservatively replay the same two
    memory inequalities: immediate prompt space and total prompt-plus-future
    reservation space. The projection is read-only and component-private.

    Requests held by the session admission gate are excluded because its
    existing frontier already models them with richer residency semantics.
    Queueing caused by the request-slot ceiling is excluded because memory
    growth cannot relieve it.
    """

    queue = physical_state.get("queue") or {}
    if not bool(queue.get("running_batch_is_full", False)):
        return {"points": (), "live_waiting_root_count": 0, "complete": True}

    pending = [
        row
        for row in physical_state.get("pending_requests", ()) or ()
        if isinstance(row, Mapping)
        and str(row.get("admission_result") or "") != "CMM_SESSION_PAUSED"
    ]
    if not pending:
        return {"points": (), "live_waiting_root_count": 0, "complete": True}

    running_count = max(0, int(queue.get("running_count", 0) or 0))
    slot_probe = getattr(scheduler, "get_num_allocatable_reqs", None)
    if callable(slot_probe):
        try:
            available_slots = max(0, int(slot_probe(running_count)))
        except (TypeError, ValueError):
            available_slots = len(pending)
    else:
        available_slots = len(pending)
    if available_slots <= 0:
        return {
            "points": (),
            "live_waiting_root_count": len(pending),
            "complete": True,
        }
    pending = pending[:available_slots]

    memory = physical_state.get("memory") or {}
    available = max(0, int(memory.get("available_token_blocks", 0) or 0))
    evictable = max(0, int(memory.get("evictable_token_blocks", 0) or 0))
    physical_headroom = available + evictable
    try:
        growth_ratio = max(
            0.0, float(getattr(scheduler, "new_token_ratio", 1.0))
        )
    except (TypeError, ValueError):
        growth_ratio = 1.0
    running_growth = sum(
        max(0, int(row.get("remaining_generation_bound_tokens", 0) or 0))
        for row in physical_state.get("running_requests", ()) or ()
        if isinstance(row, Mapping)
    )
    total_headroom = physical_headroom - int(
        math.ceil(growth_ratio * running_growth)
    )

    prompt_sum = 0
    total_sum = 0
    thresholds: list[int] = []
    for row in pending:
        prompt = max(
            0, int(row.get("admission_prompt_demand_tokens", 0) or 0)
        )
        growth = max(
            0, int(row.get("remaining_generation_bound_tokens", 0) or 0)
        )
        prompt_sum += prompt
        total_sum += prompt + int(math.ceil(growth_ratio * growth))
        thresholds.append(
            max(
                0,
                prompt_sum - physical_headroom,
                total_sum - total_headroom,
            )
        )

    baseline = sum(1 for threshold in thresholds if threshold <= 0)
    growth_thresholds = thresholds[baseline:]
    if not growth_thresholds:
        return {
            "baseline_admissible_root_count": baseline,
            "points": (),
            "live_waiting_root_count": len(pending),
            "complete": True,
        }

    # Preserve first relief, geometric root-count milestones, and full relief.
    limit = max(2, int(maximum_points))
    count = len(growth_thresholds)
    ranks = {1, count}
    rank = 2
    while rank < count:
        ranks.add(rank)
        rank *= 2
    if len(ranks) > limit:
        ordered = sorted(ranks)
        last = len(ordered) - 1
        ranks = {
            ordered[round(slot * last / (limit - 1))]
            for slot in range(limit)
        }
    points = []
    last_threshold = -1
    for admitted in sorted(ranks):
        threshold = int(growth_thresholds[admitted - 1])
        if threshold <= last_threshold:
            points[-1]["additional_admissible_session_count"] = admitted
            continue
        points.append(
            {
                "additional_capacity_tokens": threshold,
                "additional_admissible_session_count": admitted,
            }
        )
        last_threshold = threshold
    return {
        "baseline_admissible_root_count": baseline,
        "points": tuple(points),
        "live_waiting_root_count": len(pending),
        "complete": True,
    }


def _merge_capacity_relief_frontiers(
    session_frontier: Mapping[str, Any],
    waiting_frontier: Mapping[str, Any],
) -> dict[str, Any]:
    """Conservatively merge independent local admission projections."""

    session_points = tuple(session_frontier.get("points", ()) or ())
    waiting_points = tuple(waiting_frontier.get("points", ()) or ())
    breakpoints = sorted(
        {
            max(0, int(row.get("additional_capacity_tokens", 0) or 0))
            for row in (*session_points, *waiting_points)
            if isinstance(row, Mapping)
        }
    )

    def roots_at(points: tuple[Any, ...], target: int) -> int:
        result = 0
        for row in points:
            if not isinstance(row, Mapping):
                continue
            if max(0, int(row.get("additional_capacity_tokens", 0) or 0)) <= target:
                result = max(
                    result,
                    max(
                        0,
                        int(
                            row.get("additional_admissible_session_count", 0)
                            or 0
                        ),
                    ),
                )
        return result

    points = []
    last_roots = 0
    for breakpoint in breakpoints:
        roots = max(
            roots_at(session_points, breakpoint),
            roots_at(waiting_points, breakpoint),
        )
        if roots <= last_roots:
            continue
        points.append(
            {
                "additional_capacity_tokens": breakpoint,
                "additional_admissible_session_count": roots,
            }
        )
        last_roots = roots
    return {
        "baseline_admissible_session_count": max(
            0,
            int(session_frontier.get("baseline_admissible_session_count", 0) or 0),
            int(waiting_frontier.get("baseline_admissible_root_count", 0) or 0),
        ),
        "live_paused_session_count": max(
            0, int(session_frontier.get("live_paused_session_count", 0) or 0)
        ),
        "live_waiting_root_count": max(
            0, int(waiting_frontier.get("live_waiting_root_count", 0) or 0)
        ),
        "available_active_slots": max(
            0, int(session_frontier.get("available_active_slots", 0) or 0)
        ),
        "points": tuple(points),
        "complete": bool(session_frontier.get("complete", False))
        and bool(waiting_frontier.get("complete", False)),
    }


def _component_admission_safety(
    physical_state: Mapping[str, Any],
    *,
    target_budget_bytes: int,
    source_budget_bytes: int | None,
) -> Mapping[str, Any]:
    """Return an opaque CMM feasibility quote for a candidate shrink.

    This is deliberately implemented at the CMM boundary.  The GMM never
    sees prefill/decode, model type, or cache-specific eviction rules; it only
    receives the boolean/status projection below.  The SGLang adapter may use
    its native request bounds internally because it is the component that
    owns admission safety.
    """

    geometry = physical_state.get("geometry", {})
    memory = physical_state.get("memory", {})
    page_group_bytes = max(1, int(geometry.get("page_group_bytes", 0) or 0))
    tokens_per_group = max(1, int(geometry.get("tokens_per_page_group", 0) or 0))
    target = max(0, int(target_budget_bytes))
    # Only mandatory service locks belong to the liveness floor.  Semantic
    # retention is deliberately preemptible by the CMM and must not make an
    # otherwise idle component look impossible to shrink.  Request rows are
    # an opaque service reservation to the GMM; their component-specific
    # interpretation remains entirely inside this adapter.
    locked = max(
        0,
        int(
            memory.get(
                "mandatory_service_locked_token_blocks",
                memory.get("locked_token_blocks", 0),
            )
            or 0
        ),
    )
    bounds = []
    for key in ("running_requests", "pending_requests"):
        for row in physical_state.get(key, ()) or ():
            if not isinstance(row, Mapping):
                continue
            generation = max(
                0, int(row.get("requested_generation_bound_tokens", 0) or 0)
            )
            # A running request's prompt is already represented by locked
            # state; only its future growth remains.  A pending request uses
            # the same prefix-aware, chunk-aware incremental demand consumed
            # by native PrefillAdder rather than charging its full historical
            # prompt a second time.
            bounds.append(
                max(0, int(row.get("admission_demand_tokens", 0) or 0))
                if key == "pending_requests"
                else generation
            )
    largest_service_bound = max(bounds, default=0)
    try:
        margin_tokens = max(
            0,
            int(os.getenv(_ADMISSION_SAFETY_MARGIN_ENV, "1")),
        )
    except (TypeError, ValueError):
        margin_tokens = 1

    required_tokens = locked + largest_service_bound + margin_tokens
    target_pages = target // page_group_bytes
    capacity_tokens = target_pages * tokens_per_group
    feasible = capacity_tokens >= required_tokens
    status = "SAFE" if feasible else "ADMISSION_UNSAFE"
    required_budget_bytes = (
        (required_tokens + tokens_per_group - 1) // tokens_per_group
    ) * page_group_bytes
    return {
        "status": status,
        "feasible": feasible,
        "required_budget_bytes": int(required_budget_bytes),
        "admission_margin_bytes": int(margin_tokens * max(1, int(geometry.get("token_block_bytes", 1) or 1))),
        "target_budget_bytes": target,
    }


def _progress_preserving_transition_safety(
    physical_state: Mapping[str, Any],
    *,
    target_budget_bytes: int,
) -> Mapping[str, Any]:
    """Compile a post-transition liveness floor without exposing its cause.

    A normal shrink preview accounts for all currently locked service state.
    That is the right bound for a non-disruptive transition, but it is too
    strong for a component that can preserve progress by returning selected
    work to its own scheduler before releasing residency. After that private
    operation, the target must still serve the largest individual live work
    item. Only the resulting byte floor and progress guarantee leave the CMM.
    """

    geometry = physical_state.get("geometry", {})
    page_group_bytes = max(1, int(geometry.get("page_group_bytes", 0) or 0))
    tokens_per_group = max(
        1, int(geometry.get("tokens_per_page_group", 0) or 0)
    )
    live_bounds = []
    for key in ("running_requests", "pending_requests"):
        for row in physical_state.get(key, ()) or ():
            if not isinstance(row, Mapping):
                continue
            if key == "pending_requests":
                bound = max(
                    0, int(row.get("admission_demand_tokens", 0) or 0)
                )
            else:
                # Returned work may reconstruct its full input before
                # continuing. Charge that input plus remaining bounded growth.
                bound = max(0, int(row.get("input_tokens", 0) or 0)) + max(
                    0,
                    int(
                        row.get("remaining_generation_bound_tokens", 0)
                        or 0
                    ),
                )
            live_bounds.append(bound)
    try:
        margin_tokens = max(
            0, int(os.getenv(_ADMISSION_SAFETY_MARGIN_ENV, "1"))
        )
    except (TypeError, ValueError):
        margin_tokens = 1
    required_tokens = max(live_bounds, default=0) + margin_tokens
    required_budget = (
        (required_tokens + tokens_per_group - 1) // tokens_per_group
    ) * page_group_bytes
    target = max(0, int(target_budget_bytes))
    return {
        "schema_version": "ame.component-transition-safety.v1",
        "feasible": target >= required_budget,
        "minimum_target_budget_bytes": int(required_budget),
        "target_budget_bytes": target,
        "completion_guarantee": "PROGRESS_PRESERVED",
        "component_native_state_exposed": False,
    }


def _attached_session_nodes(
    tree_cache: Any, registry: Mapping[Any, Any]
) -> tuple[dict[str, dict[int, Any]], dict[str, int]]:
    """Validate indexed ownership without walking the entire radix tree.

    ``session_to_nodes`` is maintained on every ownership/path mutation. A
    WeakSet may briefly retain a Python node after radix eviction, so registry
    membership alone is not physical-residency authority. The old stamp path
    solved that by materializing *all* radix nodes before every observation.
    That made a passive control read O(total cache nodes) in the inference
    scheduler.

    A node is live exactly when its parent still names it and that parent chain
    reaches this cache's root. Memoizing that predicate visits only indexed
    session paths (and their ancestors), preserving the detached-node check
    without turning unrelated anonymous cache state into control-plane work.
    """

    root = getattr(tree_cache, "root_node", None)
    attached: dict[int, bool] = {id(root): True} if root is not None else {}

    def is_attached(node: Any, visiting: set[int] | None = None) -> bool:
        identity = id(node)
        known = attached.get(identity)
        if known is not None:
            return known
        if root is None or node is None:
            attached[identity] = False
            return False
        if visiting is None:
            visiting = set()
        if identity in visiting:
            attached[identity] = False
            return False
        visiting.add(identity)
        parent = getattr(node, "parent", None)
        # Older/simple radix nodes may not expose ``parent`` for direct root
        # children. Preserve that supported representation without accepting
        # an arbitrary detached WeakSet member as resident.
        if parent is None:
            root_children = getattr(root, "children", None)
            result = bool(
                isinstance(root_children, Mapping)
                and any(child is node for child in root_children.values())
            )
            visiting.discard(identity)
            attached[identity] = result
            return result
        children = getattr(parent, "children", None)
        directly_linked = bool(
            parent is not None
            and isinstance(children, Mapping)
            and any(child is node for child in children.values())
        )
        result = directly_linked and is_attached(parent, visiting)
        visiting.discard(identity)
        attached[identity] = result
        return result

    tracked: dict[str, dict[int, Any]] = {}
    detached: dict[str, int] = {}
    for raw_session, raw_nodes in list(registry.items()):
        session_id = str(raw_session)
        bucket = tracked.setdefault(session_id, {})
        detached_count = 0
        for node in list(raw_nodes or ()):
            if is_attached(node):
                bucket[id(node)] = node
            else:
                detached_count += 1
        detached[session_id] = detached_count
    return tracked, detached


def _session_rows(tree_cache: Any) -> tuple[list[dict[str, Any]], dict[str, int]]:
    _sr_profile = _materialize_profile_enabled()
    if _sr_profile:
        _sr_t0 = time.monotonic_ns()

    registry = getattr(tree_cache, "session_to_nodes", None) or {}
    tracked, detached_tracked = _attached_session_nodes(tree_cache, registry)

    if _sr_profile:
        _sr_t1 = time.monotonic_ns()

    # Build ownership once per physical radix node.  The previous
    # implementation first expanded node ownership into one dictionary per
    # session and then re-read the same node attributes while visiting every
    # owner.  Shared prefixes therefore made a passive state observation
    # O(sum(session path lengths)) with a large Python constant in the SGLang
    # scheduler thread.  ``nodes`` and ``owners`` retain exactly the same
    # information, but each node's ownership metadata is materialized once.
    unique_nodes: dict[int, Any] = {}
    current_owners: dict[int, set[str]] = {}
    for session_id, session_nodes in tracked.items():
        for identity, node in session_nodes.items():
            unique_nodes[identity] = node
            current_owners.setdefault(identity, set()).add(session_id)
    owners: dict[int, set[str]] = {
        identity: set(session_ids)
        for identity, session_ids in current_owners.items()
    }
    for identity, node in unique_nodes.items():
        node_owners = owners[identity]
        for attr in ("session_ids", "stale_session_ids"):
            node_owners.update(
                str(raw_session)
                for raw_session in set(getattr(node, attr, None) or ())
            )

    if _sr_profile:
        _sr_t2 = time.monotonic_ns()

    admission = getattr(tree_cache, _ADMISSION_STATE_ATTR, None) or {}
    paused = set((getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None) or {}).keys())
    session_ids = sorted(
        {str(k) for k in registry}
        | {session_id for node_owners in owners.values() for session_id in node_owners}
        | {str(k) for k in admission}
    )
    evictable_leaves = {id(node) for node in set(getattr(tree_cache, "evictable_leaves", None) or ())}

    if _sr_profile:
        _sr_t3 = time.monotonic_ns()

    counters = {
        session_id: {
            "owned_node_count": 0,
            "exclusive_resident_tokens": 0,
            "shared_resident_tokens": 0,
            "host_backed_tokens": 0,
            "evictable_leaf_tokens": 0,
            "locked_tokens": 0,
        }
        for session_id in session_ids
    }
    unique_resident_tokens = 0
    unique_shared_tokens = 0
    unique_evictable_tokens = 0
    unique_locked_tokens = 0
    for identity, node in unique_nodes.items():
        node_owners = owners[identity]
        resident = _length(getattr(node, "value", None))
        host_backed = _length(getattr(node, "host_value", None))
        shared = len(node_owners) > 1
        locked = resident and int(getattr(node, "lock_ref", 0) or 0) > 0
        evictable = resident and not locked and identity in evictable_leaves

        if resident:
            unique_resident_tokens += resident
            if shared:
                unique_shared_tokens += resident
            if locked:
                unique_locked_tokens += resident
            elif evictable:
                unique_evictable_tokens += resident

        for session_id in node_owners:
            values = counters[session_id]
            values["owned_node_count"] += 1
            values["host_backed_tokens"] += host_backed
            if shared:
                values["shared_resident_tokens"] += resident
            else:
                values["exclusive_resident_tokens"] += resident
            if locked:
                values["locked_tokens"] += resident
            elif evictable:
                values["evictable_leaf_tokens"] += resident

    rows = []
    for session_id in session_ids:
        current_nodes = tracked.get(session_id, {})
        tracked_resident = sum(
            _length(getattr(node, "value", None)) for node in current_nodes.values()
        )
        values = counters[session_id]
        state = admission.get(session_id)
        raw_status = getattr(state, "status", None)
        inflight = getattr(state, "inflight_count", 0)
        rows.append(
            {
                "resource_scope_id": session_id,
                "tracked_node_count": len(current_nodes),
                "detached_tracked_node_count": detached_tracked.get(
                    session_id, 0
                ),
                "owned_node_count": values["owned_node_count"],
                "resident_path_tokens": tracked_resident,
                "exclusive_resident_tokens": values[
                    "exclusive_resident_tokens"
                ],
                "shared_resident_tokens": values["shared_resident_tokens"],
                "host_backed_tokens": values["host_backed_tokens"],
                "evictable_leaf_tokens": values["evictable_leaf_tokens"],
                "locked_tokens": values["locked_tokens"],
                "admission_state": _STATUS_NAMES.get(raw_status, "UNOBSERVED"),
                "inflight_count": max(0, int(inflight or 0)),
                "paused_membership": session_id in paused,
            }
        )
    summary = {
        "session_count": len(rows),
        "session_attributed_unique_resident_tokens": unique_resident_tokens,
        "cross_session_shared_unique_resident_tokens": unique_shared_tokens,
        "observed_unique_evictable_leaf_tokens": unique_evictable_tokens,
        "observed_unique_locked_tokens": unique_locked_tokens,
        "logical_session_resident_path_tokens": sum(
            row["resident_path_tokens"] for row in rows
        ),
    }

    if _sr_profile:
        _sr_t5 = time.monotonic_ns()
        total_nodes = sum(len(nodes) for nodes in tracked.values())
        total_owned = sum(row["owned_node_count"] for row in rows)
        sr_total_ms = (_sr_t5 - _sr_t0) / 1e6
        if sr_total_ms > 10:
            logger.warning(
                "[ame-session-rows-profile] total_ms=%.1f "
                "attached_ms=%.1f ownership_ms=%.1f index_ms=%.1f "
                "per_session_ms=%.1f "
                "sessions=%d tracked_nodes=%d owned_nodes=%d "
                "evictable_leaves=%d",
                sr_total_ms,
                (_sr_t1 - _sr_t0) / 1e6,
                (_sr_t2 - _sr_t1) / 1e6,
                (_sr_t3 - _sr_t2) / 1e6,
                (_sr_t5 - _sr_t3) / 1e6,
                len(session_ids),
                total_nodes,
                total_owned,
                len(evictable_leaves),
            )

    return rows, summary


def materialize_cmm_physical_state(
    scheduler: Any, component_instance_id: str
) -> Mapping[str, Any]:
    """Materialize one immutable read-only state at a scheduler safe point."""

    profile = (
        _MaterializeProfile() if _materialize_profile_enabled() else None
    )
    if profile is not None:
        profile.start()

    component_instance_id = _text("component_instance_id", component_instance_id)
    tree_cache = getattr(scheduler, "tree_cache", None)
    token_allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if token_allocator is None and tree_cache is not None:
        token_allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    allocator = getattr(token_allocator, "kvcached_allocator", None)
    if tree_cache is None or allocator is None:
        raise AMECMMStateStampError("KVCached scheduler allocator is unavailable")
    page_allocator = getattr(allocator, "page_allocator", None)
    if page_allocator is None:
        raise AMECMMStateStampError("KVCached page allocator is unavailable")

    layers = _positive_int("num_layers", int(getattr(allocator, "num_layers", 0)))
    buffers = _positive_int(
        "num_kv_buffers", int(getattr(allocator, "num_kv_buffers", 0))
    )
    block_bytes = _positive_int(
        "block_mem_size", int(getattr(allocator, "block_mem_size", 0))
    )
    tensor_page_bytes = _positive_int(
        "page_size", int(getattr(page_allocator, "page_size", 0))
    )
    per_layer_bytes = _positive_int("mem_size", int(getattr(allocator, "mem_size", 0)))
    ipc_name = str(
        getattr(getattr(page_allocator, "mem_info_tracker", None), "ipc_name", "")
        or ""
    )

    if profile is not None:
        profile.mark("allocator_attrs")

    mem_info = get_kv_cache_limit(ipc_name) if ipc_name else None
    terminal = None
    if ipc_name:
        try:
            terminal = read_budget_terminal(ipc_name)
        except (AMEBudgetTerminalError, OSError):
            terminal = None
    if terminal is not None and terminal.get("component_instance_id") != component_instance_id:
        terminal = None

    if profile is not None:
        profile.mark("shm_budget_terminal")

    running = _requests(getattr(scheduler, "running_batch", None))
    waiting = list(getattr(scheduler, "waiting_queue", []) or [])
    token_page_size = max(1, int(getattr(token_allocator, "page_size", 1) or 1))
    paused = {
        str(item)
        for item in (getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None) or {}).keys()
    }

    if profile is not None:
        profile.mark("request_queue_read")

    sessions, session_summary = _session_rows(tree_cache)

    if profile is not None:
        profile.mark("session_rows")

    allocated = _safe_int_call(allocator, "_get_num_alloced_blocks")
    reported_evictable = _safe_int_call(tree_cache, "evictable_size")
    reported_locked = _safe_int_call(tree_cache, "protected_size")

    if profile is not None:
        profile.mark("allocator_counters")

    semantic_only_locked = semantic_only_locked_token_blocks(tree_cache)

    if profile is not None:
        profile.mark("semantic_lock_scan")
    mandatory_locked = (
        None
        if reported_locked is None
        else max(0, reported_locked - semantic_only_locked)
    )
    session_unique = session_summary["session_attributed_unique_resident_tokens"]
    counter_invariants = {
        "reported_evictable_nonnegative": (
            reported_evictable is not None and reported_evictable >= 0
        ),
        "reported_locked_nonnegative": reported_locked is not None and reported_locked >= 0,
        "semantic_only_locked_not_above_reported_locked": (
            reported_locked is not None
            and semantic_only_locked <= reported_locked
        ),
        "session_residency_not_above_allocated": (
            allocated is None or session_unique <= allocated
        ),
    }
    state = {
        "schema_version": PHYSICAL_SCHEMA,
        "component_instance_id": component_instance_id,
        "ipc_name": ipc_name or None,
        "component_boot_id": None if terminal is None else terminal.get("component_boot_id"),
        "budget": {
            "desired_bytes": None if mem_info is None else int(mem_info.total_size),
            "actual_bytes": per_layer_bytes * layers * buffers,
            "target_bytes": (
                None
                if getattr(allocator, "target_num_blocks", None) is None
                else int(allocator.target_num_blocks) * block_bytes * layers * buffers
            ),
            "in_shrink": bool(getattr(allocator, "in_shrink", False)),
            "strong_terminal_digest": (
                None
                if terminal is None or terminal.get("strong_terminal") is not True
                else terminal.get("terminal_digest")
            ),
            "applied_budget_generation": (
                None if terminal is None else terminal.get("applied_budget_generation")
            ),
        },
        "memory": {
            "mapped_resident_bytes": _safe_int_call(allocator, "get_mapped_memory_size"),
            "used_bytes": None if mem_info is None else int(mem_info.used_size),
            "prealloc_bytes": None if mem_info is None else int(mem_info.prealloc_size),
            "allocated_token_blocks": allocated,
            "available_token_blocks": _logical_available_blocks(allocator),
            "evictable_token_blocks": reported_evictable,
            "locked_token_blocks": reported_locked,
            "semantic_only_locked_token_blocks": semantic_only_locked,
            "mandatory_service_locked_token_blocks": mandatory_locked,
            "session_attributed_unique_resident_tokens": session_unique,
            "unattributed_allocated_token_blocks": (
                None if allocated is None else max(0, allocated - session_unique)
            ),
            **{
                key: value
                for key, value in session_summary.items()
                if key != "session_attributed_unique_resident_tokens"
            },
        },
        "queue": {
            "running_count": len(running),
            "pending_count": len(waiting),
            "running_batch_is_full": bool(
                getattr(getattr(scheduler, "running_batch", None), "batch_is_full", False)
            ),
            "empty_prefill_reopen_count": max(
                0,
                int(
                    getattr(
                        scheduler,
                        "_kvcached_empty_prefill_reopen_count",
                        0,
                    )
                    or 0
                ),
            ),
            "running_request_ids": sorted(
                str(getattr(req, "rid", "") or "") for req in running
            ),
            "pending_request_ids": sorted(
                str(getattr(req, "rid", "") or "") for req in waiting
            ),
        },
        # Public, component-neutral progress contract.  The scheduler may
        # provide a fresher instantaneous shortage; otherwise derive the same
        # byte floor from this coherent safe-point state below.
        "service_progress": None,
        "sessions": sessions,
        "pending_requests": [
            _request_row(
                req,
                waiting=True,
                paused=paused,
                page_size=token_page_size,
            )
            for req in waiting
        ],
        "running_requests": [
            _request_row(
                req,
                waiting=False,
                paused=paused,
                page_size=token_page_size,
            )
            for req in running
        ],
        "geometry": {
            "num_layers": layers,
            "num_kv_buffers": buffers,
            "token_block_bytes": block_bytes,
            "tensor_page_bytes": tensor_page_bytes,
            "tokens_per_page_group": tensor_page_bytes // block_bytes,
            "page_group_bytes": tensor_page_bytes * layers * buffers,
        },
        "physical_accounting": {
            "invariants": counter_invariants,
            "consistent": all(counter_invariants.values()),
            "reported_minus_observed_evictable_tokens": (
                None
                if reported_evictable is None
                else reported_evictable
                - session_summary["observed_unique_evictable_leaf_tokens"]
            ),
            "reported_minus_observed_locked_tokens": (
                None
                if reported_locked is None
                else reported_locked
                - session_summary["observed_unique_locked_tokens"]
            ),
            "observed_counters_are_lower_bounds": True,
        },
        "control_plane_observability": {
            **{
                str(hook): {
                    str(key): int(value)
                    for key, value in row.items()
                    if isinstance(value, int) and not isinstance(value, bool)
                }
                for hook, row in (
                    getattr(scheduler, _CONTROL_HOOK_STATS_ATTR, None) or {}
                ).items()
                if isinstance(row, Mapping)
            },
            **(
                {
                    "session_admission": {
                        str(key): int(value)
                        for key, value in admission_control.items()
                        if isinstance(value, int) and not isinstance(value, bool)
                    }
                }
                if isinstance(
                    admission_control := getattr(
                        tree_cache, "_kvcached_admission_control_stats", None
                    ),
                    Mapping,
                )
                else {}
            ),
        },
        "side_effects": False,
    }

    if profile is not None:
        profile.mark("dict_construction")

    source_budget = int(state["budget"]["actual_bytes"])
    pending_count = int(state["queue"]["pending_count"])
    running_count = int(state["queue"]["running_count"])
    # Dynamic-budget pressure is owned by the original session admission
    # controller. It combines proactive gate pressure with an exact native
    # PrefillAdder rejection when one occurs. Lower that private token demand
    # into the component-neutral byte floor used by GMM; request/session
    # identity never crosses this boundary.
    native_pressure = admission_capacity_pressure(tree_cache)
    native_relief = _merge_capacity_relief_frontiers(
        admission_capacity_relief_frontier(tree_cache),
        _native_waiting_capacity_relief_frontier(scheduler, state),
    )
    # The aggregate uses an exact physical shortfall after native rejection
    # and the admission controller's own effective-cost equation before such
    # a rejection. Recomputing either from raw logical headroom here would
    # create a second admission model and violate the GMM/CMM boundary. The
    # pressure aggregate contains no request/session identity and this
    # safe-point path performs no CUDA query.
    native_shortage = max(
        0,
        int(
            native_pressure.get("minimum_additional_capacity_tokens", 0)
            or 0
        ),
    )
    baseline_admissible = max(
        0,
        int(native_relief.get("baseline_admissible_session_count", 0) or 0),
    )
    if (
        native_shortage == 0
        and pending_count > 0
        and baseline_admissible == 0
        and bool(native_relief.get("complete", False))
    ):
        native_shortage = min(
            (
                max(0, int(row.get("additional_capacity_tokens", 0) or 0))
                for row in native_relief.get("points", ()) or ()
                if isinstance(row, Mapping)
                and int(row.get("additional_capacity_tokens", 0) or 0) > 0
            ),
            default=0,
        )
    tokens_per_group = max(
        1, int(state["geometry"].get("tokens_per_page_group", 1) or 1)
    )
    native_extra_groups = (
        (native_shortage + tokens_per_group - 1) // tokens_per_group
        if native_shortage
        else 0
    )
    native_minimum_budget = (
        source_budget
        + native_extra_groups
        * max(1, int(state["geometry"].get("page_group_bytes", 1) or 1))
        if pending_count > 0 and native_extra_groups > 0
        else 0
    )
    minimum_budget = int(native_minimum_budget)
    blocked = pending_count > 0 and source_budget < minimum_budget
    page_group_bytes = max(
        1, int(state["geometry"].get("page_group_bytes", 1) or 1)
    )
    relief_points = []
    for row in native_relief.get("points", ()) or ():
        if not isinstance(row, Mapping):
            continue
        additional_tokens = max(
            0, int(row.get("additional_capacity_tokens", 0) or 0)
        )
        additional_groups = (
            additional_tokens + tokens_per_group - 1
        ) // tokens_per_group
        relief_points.append(
            {
                "target_budget_bytes": int(
                    source_budget + additional_groups * page_group_bytes
                ),
                "additional_admissible_root_count": max(
                    0,
                    int(
                        row.get(
                            "additional_admissible_session_count", 0
                        )
                        or 0
                    ),
                ),
            }
        )
    reclaim_intent = admission_reclaim_intent(tree_cache)
    state["service_progress"] = {
        "schema_version": "ame.component-service-progress.v1",
        "status": (
            "PROGRESS_BLOCKED"
            if blocked and running_count == 0
            else "CAPACITY_CONSTRAINED"
            if blocked
            else "IDLE"
            if pending_count == 0 and running_count == 0
            else "PROGRESSING"
        ),
        "minimum_service_budget_bytes": int(minimum_budget),
        "observed_budget_bytes": source_budget,
        "capacity_shortfall_bytes": max(0, minimum_budget - source_budget),
        "pending_work_count": pending_count,
        "running_work_count": running_count,
        "reclaim_intent": (
            None
            if reclaim_intent is None
            else {
                "active": True,
                "target_budget_bytes": int(
                    reclaim_intent["target_budget_bytes"]
                ),
                "expires_at_monotonic_ns": int(
                    reclaim_intent["expires_at_monotonic_ns"]
                ),
                "component_native_units_exposed": False,
            }
        ),
        # This private frontier is compiled by the original session CMM's
        # resume ordering and capacity predicate.  The KVCached adapter may
        # lower it into target-specific root-seconds, but its breakpoints are
        # never copied into the public component quote consumed by GMM.
        "admission_relief_frontier": {
            "schema_version": "ame.cmm-admission-relief-frontier.v1",
            "baseline_admissible_root_count": baseline_admissible,
            "live_paused_root_count": max(
                0,
                int(native_relief.get("live_paused_session_count", 0) or 0),
            ),
            "live_native_waiting_root_count": max(
                0,
                int(native_relief.get("live_waiting_root_count", 0) or 0),
            ),
            "points": relief_points,
            "complete": bool(native_relief.get("complete", False)),
            "raw_root_ids_exposed": False,
            "component_native_units_exposed": False,
        },
        "component_native_units_exposed": False,
    }

    if profile is not None:
        profile.mark("service_progress")

    result = {**state, "physical_state_digest": _physical_state_digest(state)}

    if profile is not None:
        profile.mark("physical_digest")
        profile_data = profile.finish()
        profile_data["session_count"] = len(sessions)
        profile_data["pending_count"] = pending_count
        profile_data["running_count"] = running_count
        result["_materialize_profile"] = profile_data

    return result


def _candidate_shrink_previews(
    tree_cache: Any,
    physical_state: Mapping[str, Any],
    candidate_target_budget_bytes: tuple[int, ...],
) -> tuple[Mapping[str, Any], ...]:
    """Preview candidate-local displacement without exposing it to OS state.

    Public physical aggregates and private scope-bearing groups are emitted in
    separate fields.  Only the trusted factor compiler may join the latter
    with AME continuation liveness.
    """

    if not candidate_target_budget_bytes:
        return ()
    geometry = physical_state["geometry"]
    page_group_bytes = _positive_int(
        "page_group_bytes", int(geometry["page_group_bytes"])
    )
    # Candidate targets are compared with the currently realized CMM size,
    # not an already-pending target.  During an in-flight shrink the latter
    # would make a second shrink appear harmless even though the old pages are
    # still resident.
    raw_source_budget_bytes = physical_state.get("budget", {}).get("actual_bytes")
    source_budget_bytes = (
        None
        if raw_source_budget_bytes is None
        else int(raw_source_budget_bytes)
    )
    bounded_shrink_targets = _bounded_shrink_preview_targets(
        candidate_target_budget_bytes, source_budget_bytes
    )
    preview_fn = getattr(tree_cache, "_kvcached_preview_pages_for_shrink", None)
    planned_previews: dict[int, ShrinkReclaimPreview] = {}
    preview_error_classes: dict[int, str] = {}
    conservative_recovery_superset_targets: set[int] = set()

    def progress_fallback(target: int) -> ShrinkReclaimPreview | None:
        """Return a scan-free local fallback when live locks prove it needed.

        If the ordinary admission floor is already above a target, evicting
        unlocked residency cannot make that target serviceable.  A radix scan
        is therefore both unnecessary and potentially expensive.  When the
        component's post-transition liveness floor fits, authorize its native
        progress-preserving fallback directly; the mechanism remains local.
        """

        if (
            source_budget_bytes is None
            or target >= source_budget_bytes
            or not (physical_state.get("running_requests") or ())
        ):
            return None
        admission = _component_admission_safety(
            physical_state,
            target_budget_bytes=target,
            source_budget_bytes=source_budget_bytes,
        )
        safety = _progress_preserving_transition_safety(
            physical_state,
            target_budget_bytes=target,
        )
        if admission["feasible"] or not safety["feasible"]:
            return None
        current_pages = source_budget_bytes // page_group_bytes
        target_pages = target // page_group_bytes
        return ShrinkReclaimPreview(
            status="COMPONENT_PROGRESS_FALLBACK",
            target_num_pages=target_pages,
            current_inuse_pages=current_pages,
            requested_reclaim_pages=max(0, current_pages - target_pages),
            feasible_reclaim_pages=0,
            requires_running_request_retraction=True,
            complete_scan=False,
        )

    for raw_target in candidate_target_budget_bytes:
        target = int(raw_target)
        if target % page_group_bytes == 0:
            fallback = progress_fallback(target)
            if fallback is not None:
                planned_previews[target] = fallback

    # With a bounded online preview budget, scanning only the nearest and the
    # absolute farthest target creates a pathological domain: the nearest edge
    # is usually feasible, the farthest is usually not, and every useful
    # intermediate point is hidden.  The controller then pays one resize
    # transaction per allocation unit for minutes.  A complete farthest scan
    # already reports the exact number of reclaimable pages.  Reuse that
    # physical frontier to expose the farthest candidate inside it, while
    # conservatively attributing the farthest scan's recovery groups to that
    # candidate. The same ordered frontier also yields the nearest exact
    # prefix, so the online path needs at most one radix scan and reveals no
    # component-native geometry outside the CMM stamp.
    if (
        callable(preview_fn)
        and source_budget_bytes is not None
        and _nonnegative_env_int(_MAX_SHRINK_PREVIEWS_ENV, 0) >= 2
    ):
        shrink_targets = sorted(
            {
                int(target)
                for target in candidate_target_budget_bytes
                if int(target) < source_budget_bytes
                and int(target) % page_group_bytes == 0
            }
        )
        preview_limit = _nonnegative_env_int(_MAX_SHRINK_PREVIEWS_ENV, 0)
        if len(shrink_targets) > preview_limit:
            farthest = shrink_targets[0]
            nearest = shrink_targets[-1]
            discovery = planned_previews.get(farthest)
            if discovery is None:
                try:
                    discovery = preview_fn(farthest // page_group_bytes)
                except Exception as exc:
                    preview_error_classes[farthest] = type(exc).__name__
                    discovery = None
            if isinstance(discovery, ShrinkReclaimPreview):
                # Reuse the discovery result when serializing the farthest
                # row; never enter the radix planner twice for the same target.
                planned_previews[farthest] = discovery
                current_pages = discovery.current_inuse_pages
                feasible_pages = max(0, int(discovery.feasible_reclaim_pages))
                selected_ids = tuple(discovery.selected_page_ids)
                if (
                    discovery.complete_scan
                    and current_pages is not None
                    and feasible_pages > 0
                    and len(selected_ids) >= feasible_pages
                    and discovery.state_groups
                ):
                    minimum_feasible_target_pages = max(
                        0, int(current_pages) - feasible_pages
                    )
                    feasible_targets = [
                        target
                        for target in shrink_targets
                        if target // page_group_bytes
                        >= minimum_feasible_target_pages
                        and _component_admission_safety(
                            physical_state,
                            target_budget_bytes=target,
                            source_budget_bytes=source_budget_bytes,
                        )["feasible"]
                    ]
                    if feasible_targets:
                        boundary = min(feasible_targets)
                        boundary_pages = boundary // page_group_bytes
                        requested = max(0, int(current_pages) - boundary_pages)
                        if boundary == farthest and discovery.exact_evictable_only:
                            planned_previews[boundary] = discovery
                        elif 0 < requested <= feasible_pages:
                            planned_previews[boundary] = ShrinkReclaimPreview(
                                status="EXACT_EVICTABLE_ONLY",
                                target_num_pages=boundary_pages,
                                current_inuse_pages=int(current_pages),
                                requested_reclaim_pages=requested,
                                feasible_reclaim_pages=requested,
                                selected_page_ids=selected_ids[:requested],
                                # This is deliberately a superset.  It can
                                # overestimate recovery debt but can never
                                # hide displacement from the PL/CMM join.
                                state_groups=tuple(discovery.state_groups),
                                requires_running_request_retraction=False,
                                conservative_disposition=(
                                    discovery.conservative_disposition
                                ),
                                host_backup_may_reduce_recovery_debt=(
                                    discovery.host_backup_may_reduce_recovery_debt
                                ),
                                complete_scan=True,
                            )
                            conservative_recovery_superset_targets.add(boundary)
                        bounded_shrink_targets = {nearest, boundary}
            if (
                nearest not in planned_previews
                and isinstance(discovery, ShrinkReclaimPreview)
                and discovery.complete_scan
                and discovery.current_inuse_pages is not None
            ):
                nearest_pages = nearest // page_group_bytes
                requested = max(
                    0, int(discovery.current_inuse_pages) - nearest_pages
                )
                feasible_pages = max(
                    0, int(discovery.feasible_reclaim_pages)
                )
                selected_ids = tuple(discovery.selected_page_ids)
                if 0 < requested <= feasible_pages and len(selected_ids) >= requested:
                    planned_previews[nearest] = ShrinkReclaimPreview(
                        status="EXACT_EVICTABLE_ONLY",
                        target_num_pages=nearest_pages,
                        current_inuse_pages=int(discovery.current_inuse_pages),
                        requested_reclaim_pages=requested,
                        feasible_reclaim_pages=requested,
                        selected_page_ids=selected_ids[:requested],
                        # The physical prefix is exact; group attribution is a
                        # safe superset inherited from the complete scan.
                        state_groups=tuple(discovery.state_groups),
                        requires_running_request_retraction=False,
                        conservative_disposition=(
                            discovery.conservative_disposition
                        ),
                        host_backup_may_reduce_recovery_debt=(
                            discovery.host_backup_may_reduce_recovery_debt
                        ),
                        complete_scan=True,
                    )
                    conservative_recovery_superset_targets.add(nearest)
            if nearest not in planned_previews:
                try:
                    nearest_preview = preview_fn(nearest // page_group_bytes)
                except Exception as exc:
                    preview_error_classes[nearest] = type(exc).__name__
                else:
                    if isinstance(nearest_preview, ShrinkReclaimPreview):
                        planned_previews[nearest] = nearest_preview
    records = []
    for target_budget_bytes in candidate_target_budget_bytes:
        target = _positive_int("candidate_target_budget_bytes", target_budget_bytes)
        if target % page_group_bytes != 0:
            records.append(
                {
                    "target_budget_bytes": target,
                    "target_num_pages": None,
                    "status": "UNALIGNED_TO_CMM_PAGE_GROUP",
                    "public_phys": None,
                    "private_groups": [],
                    "source_state_digest": physical_state[
                        "physical_state_digest"
                    ],
                    "actuation": None,
                    "side_effects": False,
                }
            )
            continue
        target_pages = target // page_group_bytes
        if not callable(preview_fn):
            records.append(
                {
                    "target_budget_bytes": target,
                    "target_num_pages": target_pages,
                    "status": "CMM_PREVIEW_UNAVAILABLE",
                    "public_phys": None,
                    "private_groups": [],
                    "source_state_digest": physical_state[
                        "physical_state_digest"
                    ],
                    "actuation": None,
                    "side_effects": False,
                }
            )
            continue
        if source_budget_bytes is not None and target >= source_budget_bytes:
            # A target at or above the realized budget cannot reclaim memory.
            # Avoid entering the radix shrink planner merely to rediscover the
            # same exact NOOP for every expansion candidate.
            preview = ShrinkReclaimPreview(
                status="NOOP",
                target_num_pages=target_pages,
                current_inuse_pages=source_budget_bytes // page_group_bytes,
                requested_reclaim_pages=0,
                feasible_reclaim_pages=0,
                complete_scan=True,
            )
        elif target in planned_previews:
            preview = planned_previews[target]
        elif target in preview_error_classes:
            records.append(
                {
                    "target_budget_bytes": target,
                    "target_num_pages": target_pages,
                    "status": "CMM_PREVIEW_FAILED",
                    "error_class": preview_error_classes[target],
                    "public_phys": None,
                    "private_groups": [],
                    "source_state_digest": physical_state[
                        "physical_state_digest"
                    ],
                    "actuation": None,
                    "side_effects": False,
                }
            )
            continue
        elif (
            bounded_shrink_targets is not None
            and target not in bounded_shrink_targets
        ):
            records.append(
                {
                    "target_budget_bytes": target,
                    "target_num_pages": target_pages,
                    "status": "CMM_PREVIEW_DEFERRED_CONTROL_BUDGET",
                    "public_phys": None,
                    "private_groups": [],
                    "source_state_digest": physical_state[
                        "physical_state_digest"
                    ],
                    "actuation": None,
                    "side_effects": False,
                }
            )
            continue
        else:
            try:
                preview = preview_fn(target_pages)
            except Exception as exc:
                records.append(
                    {
                        "target_budget_bytes": target,
                        "target_num_pages": target_pages,
                        "status": "CMM_PREVIEW_FAILED",
                        "error_class": type(exc).__name__,
                        "public_phys": None,
                        "private_groups": [],
                        "source_state_digest": physical_state[
                            "physical_state_digest"
                        ],
                        "actuation": None,
                        "side_effects": False,
                    }
                )
                continue
        if not isinstance(preview, ShrinkReclaimPreview):
            raise AMECMMStateStampError(
                "CMM shrink preview returned an unexpected result type"
            )
        admission_safety = _component_admission_safety(
            physical_state,
            target_budget_bytes=target,
            source_budget_bytes=source_budget_bytes,
        )
        # Physical reclaim is necessary but not sufficient: a CMM must not
        # accept a shrink that leaves its next service admission impossible.
        # Keep this status component-opaque so the GMM can fail closed without
        # knowing what kind of service request caused the reservation.
        public_phys = dict(preview.public_projection())
        public_phys["admission_safety"] = admission_safety
        progress_safety = _progress_preserving_transition_safety(
            physical_state,
            target_budget_bytes=target,
        )
        # Export the CMM's current byte-level safety frontier as an opaque
        # transition constraint.  A global allocator may project an
        # temporarily unreachable target onto this bound, but it does not
        # learn which component-native request or cache rule produced it.
        # The target-specific preview remains the sole actuation authority.
        public_phys["minimum_safe_target_budget_bytes"] = int(
            admission_safety["required_budget_bytes"]
        )
        if target in conservative_recovery_superset_targets:
            public_phys["physical_feasibility_projection"] = (
                "EXACT_FROM_COMPLETE_MAX_RECLAIM_SCAN"
            )
            public_phys["recovery_group_projection"] = (
                "CONSERVATIVE_SUPERSET"
            )
        preview_status = preview.status
        progress_preserving = bool(
            source_budget_bytes is not None
            and target < int(source_budget_bytes)
            and preview.requires_running_request_retraction
            and progress_safety["feasible"]
            and bool(physical_state.get("running_requests") or ())
            and (
                preview.complete_scan
                or preview.status
                in {
                    "COMPONENT_PROGRESS_FALLBACK",
                    "NO_COMPLETE_EVICTABLE_PLAN",
                }
            )
        )
        if progress_preserving:
            # The mechanism and victim set remain CMM-private. The adapter
            # exports only generic target feasibility and an opaque plan.
            preview_status = "EXACT_PROGRESS_PRESERVING"
            public_phys.pop("requires_running_request_retraction", None)
            public_phys["transition_safety"] = progress_safety
            public_phys["transition_safety"] = {
                **public_phys["transition_safety"],
                "target_reachability": "COMPONENT_GUARANTEED",
            }
            public_phys["minimum_safe_target_budget_bytes"] = int(
                progress_safety["minimum_target_budget_bytes"]
            )
        if (
            preview_status in {"NOOP", "EXACT_EVICTABLE_ONLY"}
            and admission_safety["feasible"] is False
            and source_budget_bytes is not None
            and target < int(source_budget_bytes)
        ):
            preview_status = "ADMISSION_UNSAFE"
        component_instance_id = str(physical_state["component_instance_id"])
        records.append(
            {
                "target_budget_bytes": target,
                "target_num_pages": target_pages,
                "status": preview_status,
                "public_phys": public_phys,
                "private_groups": [
                    {
                        # Bind cache-local block identity to the component.
                        # Parent/child engines may reuse the same numerical
                        # block IDs, but they never share physical KV state.
                        "state_group_digest": _digest(
                            {
                                "schema_version": "ame.cmm-state-group.v1",
                                "component_instance_id": component_instance_id,
                                "local_state_group_digest": (
                                    group.state_group_digest
                                ),
                            }
                        ),
                        "physically_unique_tokens": (
                            group.physically_unique_tokens
                        ),
                        "attributed_unique_tokens": (
                            group.attributed_unique_tokens
                        ),
                        "vacated_unique_tokens": group.vacated_unique_tokens,
                        "unknown_unique_tokens": group.unknown_unique_tokens,
                        "resource_scope_ids": list(group.resource_scope_ids),
                        "unattributed": not bool(group.resource_scope_ids),
                        "ownership_provenance": (
                            "INCOMPLETE_UNKNOWN"
                            if group.unknown_unique_tokens > 0
                            else "COMPLETE_MIXED_ATTRIBUTED_AND_VACATED"
                            if group.attributed_unique_tokens > 0
                            and group.vacated_unique_tokens > 0
                            else "COMPLETE_VACATED"
                            if group.vacated_unique_tokens > 0
                            else "COMPLETE_ATTRIBUTED"
                        ),
                        "conservative_disposition": (
                            preview.conservative_disposition
                        ),
                    }
                    for group in preview.state_groups
                ],
                "source_state_digest": physical_state[
                    "physical_state_digest"
                ],
                "actuation": None,
                "side_effects": False,
            }
        )
    return tuple(records)


@dataclass
class CMMStateStampTracker:
    """Assign monotone generations to immutable scheduler-safe snapshots."""

    _budget_digest: str | None = None
    _memory_digest: str | None = None
    _reservation_digest: str | None = None
    _state_digest: str | None = None
    _local_budget_generation: int = 0
    _memory_epoch: int = 0
    _reservation_generation: int = 0
    _state_sequence: int = 0

    def __post_init__(self) -> None:
        self._lock = threading.Lock()

    def observe(
        self,
        scheduler: Any,
        *,
        component_instance_id: str,
        capture_id: str,
        candidate_target_budget_bytes: tuple[int, ...] = (),
    ) -> Mapping[str, Any]:
        capture_id = _text("capture_id", capture_id)
        started = time.monotonic_ns()
        state = materialize_cmm_physical_state(scheduler, component_instance_id)
        materialized_ns = time.monotonic_ns()
        materialize_profile = state.pop("_materialize_profile", None)
        previews = _candidate_shrink_previews(
            getattr(scheduler, "tree_cache", None),
            state,
            candidate_target_budget_bytes,
        )
        previewed_ns = time.monotonic_ns()
        finished = previewed_ns
        budget_digest = _digest(state["budget"])
        memory_digest = _digest(
            {"memory": state["memory"], "sessions": state["sessions"]}
        )
        reservation_digest = _digest(
            {
                "queue": state["queue"],
                "pending_requests": state["pending_requests"],
                "running_requests": state["running_requests"],
            }
        )
        epoch_digests_ns = time.monotonic_ns()
        physical_digest = state["physical_state_digest"]
        with self._lock:
            if budget_digest != self._budget_digest:
                self._local_budget_generation += 1
                self._budget_digest = budget_digest
            if memory_digest != self._memory_digest:
                self._memory_epoch += 1
                self._memory_digest = memory_digest
            if reservation_digest != self._reservation_digest:
                self._reservation_generation += 1
                self._reservation_digest = reservation_digest
            if physical_digest != self._state_digest:
                self._state_sequence += 1
                self._state_digest = physical_digest
            terminal_generation = state["budget"]["applied_budget_generation"]
            stamp = {
                "schema_version": STAMP_SCHEMA,
                "capture_id": capture_id,
                "component_instance_id": component_instance_id,
                "state_sequence": self._state_sequence,
                "budget_generation": (
                    self._local_budget_generation
                    if terminal_generation is None
                    else int(terminal_generation)
                ),
                "budget_generation_source": (
                    "OBSERVED_LOCAL"
                    if terminal_generation is None
                    else "COMPONENT_OWNED_STRONG_TERMINAL"
                ),
                "memory_epoch": self._memory_epoch,
                "reservation_generation": self._reservation_generation,
                "capture_started_monotonic_ns": started,
                "capture_finished_monotonic_ns": finished,
                "capture_duration_ns": finished - started,
                "physical_state_digest": physical_digest,
                "physical_state": state,
                "candidate_shrink_previews": list(previews),
                "coherent_scheduler_safe_point": True,
                "physical_accounting_consistent": state["physical_accounting"][
                    "consistent"
                ],
                "actuation": None,
                "side_effects": False,
            }
            if materialize_profile is not None:
                stamp["materialize_profile"] = materialize_profile
                total_ms = materialize_profile.get("total_ms", 0)
                if total_ms > 50:
                    logger.warning(
                        "[ame-materialize-profile] component=%s "
                        "total_ms=%.1f gc_gen2=%d sessions=%d "
                        "phases=%s",
                        component_instance_id,
                        total_ms,
                        materialize_profile.get(
                            "gc_gen2_collections_during", 0
                        ),
                        materialize_profile.get("session_count", 0),
                        {
                            k: round(v / 1e6, 2)
                            for k, v in materialize_profile.get(
                                "phases", {}
                            ).items()
                        },
                    )
            stamped = {**stamp, "state_stamp_digest": _state_stamp_digest(stamp)}
        if _materialize_profile_enabled():
            stamped_ns = time.monotonic_ns()
            logger.warning(
                "[ame-observe-profile] component=%s total_ms=%.1f "
                "materialize_ms=%.1f preview_ms=%.1f epoch_digests_ms=%.1f "
                "tracker_and_stamp_digest_ms=%.1f candidates=%d sessions=%d "
                "pending=%d running=%d",
                component_instance_id,
                (stamped_ns - started) / 1e6,
                (materialized_ns - started) / 1e6,
                (previewed_ns - materialized_ns) / 1e6,
                (epoch_digests_ns - previewed_ns) / 1e6,
                (stamped_ns - epoch_digests_ns) / 1e6,
                len(candidate_target_budget_bytes),
                len(state.get("sessions") or ()),
                len(state.get("pending_requests") or ()),
                len(state.get("running_requests") or ()),
            )
        return stamped


def observe_cmm_state_stamp(
    scheduler: Any,
    *,
    component_instance_id: str,
    capture_id: str,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> Mapping[str, Any]:
    tracker = getattr(scheduler, _TRACKER_ATTR, None)
    if tracker is None:
        tracker = CMMStateStampTracker()
        setattr(scheduler, _TRACKER_ATTR, tracker)
    return tracker.observe(
        scheduler,
        component_instance_id=component_instance_id,
        capture_id=capture_id,
        candidate_target_budget_bytes=candidate_target_budget_bytes,
    )


def _journal_dir() -> Path:
    raw = os.getenv("KVCACHED_AME_STATE_STAMP_DIR", SHM_DIR)
    global _JOURNAL_DIR_CACHE
    cached = _JOURNAL_DIR_CACHE
    if cached is not None and cached[0] == raw:
        return cached[1]
    with _JOURNAL_DIR_CACHE_LOCK:
        cached = _JOURNAL_DIR_CACHE
        if cached is None or cached[0] != raw:
            cached = (raw, Path(raw).resolve())
            _JOURNAL_DIR_CACHE = cached
        return cached[1]


def _safe_ipc_name(ipc_name: str) -> str:
    value = get_ipc_name(_text("ipc_name", ipc_name))
    if value != ipc_name.lstrip("/") or value in {".", ".."}:
        raise AMECMMStateStampError("ipc_name must not contain a path")
    return value


def _request_body(
    *,
    capture_id: str,
    component_instance_id: str,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> dict[str, Any]:
    candidates = tuple(
        sorted(
            {
                _positive_int("candidate_target_budget_bytes", value)
                for value in candidate_target_budget_bytes
            }
        )
    )
    return {
        "schema_version": REQUEST_SCHEMA,
        "capture_id": _text("capture_id", capture_id),
        "component_instance_id": _text(
            "component_instance_id", component_instance_id
        ),
        "candidate_target_budget_bytes": list(candidates),
    }


def _request_key(
    *,
    capture_id: str,
    component_instance_id: str,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> str:
    return _digest(
        _request_body(
            capture_id=capture_id,
            component_instance_id=component_instance_id,
            candidate_target_budget_bytes=candidate_target_budget_bytes,
        )
    )


def state_stamp_protocol_paths(
    ipc_name: str,
    *,
    capture_id: str,
    component_instance_id: str,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> Mapping[str, Path]:
    name = _safe_ipc_name(ipc_name)
    key = _request_key(
        capture_id=capture_id,
        component_instance_id=component_instance_id,
        candidate_target_budget_bytes=candidate_target_budget_bytes,
    )
    base = _journal_dir() / f"kvcached_ame_state_stamp_{name}"
    pending = base / "pending"
    inflight = base / "inflight"
    terminals = base / "terminals"
    return {
        "directory": base,
        "pending_directory": pending,
        "inflight_directory": inflight,
        "terminal_directory": terminals,
        "notification": base / "pending-notification.bin",
        "request": pending / f"{key}.request.json",
        "inflight": inflight / f"{key}.request.json",
        "terminal": terminals / f"{key}.terminal.json",
    }


def _atomic_write_json(
    path: Path, value: Mapping[str, Any], *, sync: bool = True
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    payload = _canonical_json(value) + "\n"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            if sync:
                os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            os.chmod(path, 0o666)
        except OSError:
            pass
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


class _TerminalWriter:
    """Publish completed CMM observations outside the inference scheduler.

    The safe point owns the coherent observation, but terminal JSON encoding,
    tmpfs flush and rename are transport work.  Keeping transport on a daemon
    thread prevents those operations from delaying the next GPU batch.  A
    request is first moved from ``pending`` to ``inflight`` atomically, so the
    scheduler cannot observe the same request twice while publication is in
    progress.
    """

    def __init__(self) -> None:
        self._queue: queue.SimpleQueue[
            tuple[Path, Path, Mapping[str, Any]]
        ] = queue.SimpleQueue()
        self._thread = threading.Thread(
            target=self._run,
            name="kvcached-cmm-terminal-writer",
            daemon=True,
        )
        self._thread.start()

    def submit(
        self,
        *,
        terminal_path: Path,
        inflight_path: Path,
        terminal: Mapping[str, Any],
    ) -> None:
        self._queue.put((terminal_path, inflight_path, terminal))

    def _run(self) -> None:
        while True:
            terminal_path, inflight_path, terminal = self._queue.get()
            try:
                # Journals live in shared memory. Atomic rename is the reader
                # visibility boundary; disk-style fsync adds no reboot
                # durability here and caused scheduler-visible stalls.
                _atomic_write_json(terminal_path, terminal, sync=False)
                try:
                    inflight_path.unlink()
                except FileNotFoundError:
                    pass
            except Exception:
                logger.exception(
                    "CMM state-stamp terminal publication failed: %s",
                    terminal_path,
                )


def _terminal_writer(scheduler: Any) -> _TerminalWriter:
    writer = getattr(scheduler, _TERMINAL_WRITER_ATTR, None)
    if writer is None:
        writer = _TerminalWriter()
        setattr(scheduler, _TERMINAL_WRITER_ATTR, writer)
    return writer


def _notification_channel(path: Path) -> mmap.mmap:
    """Return a process-cached shared-memory doorbell for one CMM journal.

    Scheduler hot paths must not issue a filesystem stat every 100 ms.  Even a
    tmpfs syscall becomes a Linux descheduling point under 100-container CPU
    pressure and was observed as periodic 50--400 ms inference gaps.  The
    fixed-size mmap is opened once per process; unchanged safe points then do
    one memory read and no syscall.  Request/terminal payloads remain in the
    auditable file journal and are touched only when this key changes.
    """

    key = str(path)
    with _NOTIFICATION_CHANNELS_LOCK:
        channel = _NOTIFICATION_CHANNELS.get(key)
        if channel is not None:
            return channel
        path.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
        try:
            if os.fstat(fd).st_size != _NOTIFICATION_BYTES:
                os.ftruncate(fd, _NOTIFICATION_BYTES)
            channel = mmap.mmap(fd, _NOTIFICATION_BYTES, access=mmap.ACCESS_WRITE)
        finally:
            os.close(fd)
        try:
            os.chmod(path, 0o666)
        except OSError:
            pass
        _NOTIFICATION_CHANNELS[key] = channel
        return channel


def _publish_notification(path: Path, request_name: str) -> None:
    raw_key = request_name.removesuffix(".request.json").encode("ascii")
    if len(raw_key) != _NOTIFICATION_BYTES:
        raise AMECMMStateStampError("invalid state-stamp notification key")
    channel = _notification_channel(path)
    channel.seek(0)
    channel.write(raw_key)
    channel.flush()


def _read_json(path: Path) -> Mapping[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise AMECMMStateStampError(f"invalid state-stamp journal: {path}") from exc
    if not isinstance(value, Mapping):
        raise AMECMMStateStampError("state-stamp journal must contain an object")
    return value


def commit_cmm_state_request(
    ipc_name: str,
    *,
    capture_id: str,
    component_instance_id: str,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> Mapping[str, Any]:
    """Idempotently request a read-only scheduler-safe snapshot."""

    body = _request_body(
        capture_id=capture_id,
        component_instance_id=component_instance_id,
        candidate_target_budget_bytes=candidate_target_budget_bytes,
    )
    request = {**body, "request_digest": _digest(body)}
    paths = state_stamp_protocol_paths(
        ipc_name,
        capture_id=capture_id,
        component_instance_id=component_instance_id,
        candidate_target_budget_bytes=candidate_target_budget_bytes,
    )
    path = paths["request"]
    # A served request is removed from the pending directory.  Preserve
    # idempotence without recreating it: the immutable terminal binds the
    # same request digest and is the durable completion record.
    terminal = _read_json(paths["terminal"])
    if terminal is not None:
        terminal = _validate_terminal(terminal)
        if terminal.get("request_digest") != request["request_digest"]:
            raise AMECMMStateStampError("state-stamp request identity collision")
        return request
    inflight = _read_json(paths["inflight"])
    if inflight is not None:
        if inflight != request:
            raise AMECMMStateStampError("state-stamp request identity collision")
        return request

    def notify_scheduler() -> None:
        # The request file is durable before the shared-memory doorbell rings.
        # A scan triggered by the latest key drains all pending requests, so
        # concurrent producers are not lost.
        _publish_notification(paths["notification"], path.name)

    existing = _read_json(path)
    if existing is not None:
        if existing != request:
            raise AMECMMStateStampError("state-stamp request identity collision")
        notify_scheduler()
        return existing
    try:
        _atomic_write_json(path, request)
    except FileExistsError:
        existing = _read_json(path)
        if existing != request:
            raise AMECMMStateStampError("state-stamp request identity collision")
    notify_scheduler()
    return request


def _validate_request(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if set(value) != {
        "schema_version",
        "capture_id",
        "component_instance_id",
        "candidate_target_budget_bytes",
        "request_digest",
    }:
        raise AMECMMStateStampError("state-stamp request fields do not match schema")
    body = _request_body(
        capture_id=value["capture_id"],
        component_instance_id=value["component_instance_id"],
        candidate_target_budget_bytes=tuple(
            value["candidate_target_budget_bytes"]
        ),
    )
    if value["schema_version"] != REQUEST_SCHEMA or value["request_digest"] != _digest(body):
        raise AMECMMStateStampError("state-stamp request digest mismatch")
    return value


def _validate_terminal(value: Mapping[str, Any]) -> Mapping[str, Any]:
    if value.get("schema_version") != TERMINAL_SCHEMA:
        raise AMECMMStateStampError("unexpected state-stamp terminal schema")
    if value.get("terminal_digest") != _terminal_digest(value):
        raise AMECMMStateStampError("state-stamp terminal digest mismatch")
    stamp = value.get("state_stamp")
    if isinstance(stamp, Mapping):
        physical = stamp.get("physical_state")
        if not isinstance(physical, Mapping):
            raise AMECMMStateStampError("state stamp has no physical state")
        if stamp.get("physical_state_digest") != _physical_state_digest(physical):
            raise AMECMMStateStampError("physical state digest mismatch")
        if stamp.get("state_stamp_digest") != _state_stamp_digest(stamp):
            raise AMECMMStateStampError("state stamp digest mismatch")
    return value


def read_cmm_state_terminal(
    ipc_name: str,
    *,
    capture_id: str,
    component_instance_id: str,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> Mapping[str, Any] | None:
    path = state_stamp_protocol_paths(
        ipc_name,
        capture_id=capture_id,
        component_instance_id=component_instance_id,
        candidate_target_budget_bytes=candidate_target_budget_bytes,
    )["terminal"]
    value = _read_json(path)
    return None if value is None else _validate_terminal(value)


def wait_cmm_state_terminal(
    ipc_name: str,
    *,
    capture_id: str,
    component_instance_id: str,
    timeout_s: float,
    poll_interval_s: float = 0.001,
    candidate_target_budget_bytes: tuple[int, ...] = (),
) -> Mapping[str, Any]:
    deadline = time.monotonic() + float(timeout_s)
    while True:
        value = read_cmm_state_terminal(
            ipc_name,
            capture_id=capture_id,
            component_instance_id=component_instance_id,
            candidate_target_budget_bytes=candidate_target_budget_bytes,
        )
        if value is not None:
            return value
        if time.monotonic() >= deadline:
            raise TimeoutError(f"CMM state stamp timed out: {component_instance_id}")
        time.sleep(max(0.0001, float(poll_interval_s)))


def serve_cmm_state_stamp_requests(
    scheduler: Any, *, max_requests: int = 32
) -> tuple[Mapping[str, Any], ...]:
    """Serve pending requests from rank zero at one scheduler safe point."""

    tree_cache = getattr(scheduler, "tree_cache", None)
    token_allocator = (
        None
        if tree_cache is None
        else getattr(tree_cache, "token_to_kv_pool_allocator", None)
    )
    allocator = getattr(token_allocator, "kvcached_allocator", None)
    page_allocator = getattr(allocator, "page_allocator", None)
    ipc_name = str(
        getattr(getattr(page_allocator, "mem_info_tracker", None), "ipc_name", "")
        or ""
    )
    component_id = os.getenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "").strip()
    if not ipc_name or not component_id:
        raise AMECMMStateStampError(
            "state stamp server requires IPC and KVCACHED_AME_COMPONENT_INSTANCE_ID"
        )
    base = _journal_dir() / f"kvcached_ame_state_stamp_{_safe_ipc_name(ipc_name)}"
    pending = base / "pending"
    inflight = base / "inflight"
    terminals = base / "terminals"
    notification_path = base / "pending-notification.bin"
    scan_state = getattr(scheduler, _REQUEST_SCAN_STATE_ATTR, None)
    if (
        not isinstance(scan_state, dict)
        or scan_state.get("directory") != str(pending)
    ):
        scan_state = {
            "directory": str(pending),
            "notification_key": None,
            "notification_channel": _notification_channel(notification_path),
        }
        setattr(scheduler, _REQUEST_SCAN_STATE_ATTR, scan_state)
    notification_key = bytes(scan_state["notification_channel"][:])
    if not notification_key.strip(b"\0"):
        return ()
    # This comparison is a pure mmap load.  The common quiescent scheduler
    # path performs no directory/file operation and cannot block on VFS.
    if scan_state.get("notification_key") == notification_key:
        return ()
    # Keep the scheduler-visible directory as a true pending queue.  Completed
    # terminals live in a different directory, so serving one request never
    # makes a later scan walk the run's full history.  The mmap key is the
    # arrival notification; an active scan is O(number of pending requests),
    # independent of run age.
    records = []
    writer = _terminal_writer(scheduler)
    limit = max(0, int(max_requests))
    if limit == 0:
        return ()
    for request_path in sorted(pending.glob("*.request.json")):
        if len(records) >= limit:
            break
        terminal_path = terminals / (
            request_path.name.removesuffix(".request.json") + ".terminal.json"
        )
        if terminal_path.is_file():
            # Recover idempotently from a process interruption after terminal
            # publication but before pending-request retirement.
            try:
                request_path.unlink()
            except FileNotFoundError:
                pass
            continue
        request = _validate_request(_read_json(request_path) or {})
        if (
            int(getattr(scheduler, "tp_size", 1) or 1) != 1
            and os.getenv(
                "KVCACHED_AME_TP_SYMMETRIC_REPRESENTATIVE", ""
            ).strip().lower() not in {"1", "true", "yes", "on"}
        ):
            status = "FAILED"
            stamp = None
            error = "TP_AGGREGATED_STATE_STAMP_UNIMPLEMENTED"
        elif request["component_instance_id"] != component_id:
            status = "FAILED"
            stamp = None
            error = "COMPONENT_INSTANCE_MISMATCH"
        else:
            status = "OBSERVED"
            stamp = observe_cmm_state_stamp(
                scheduler,
                component_instance_id=component_id,
                capture_id=request["capture_id"],
                candidate_target_budget_bytes=tuple(
                    request["candidate_target_budget_bytes"]
                ),
            )
            error = None
        body = {
            "schema_version": TERMINAL_SCHEMA,
            "status": status,
            "capture_id": request["capture_id"],
            "component_instance_id": component_id,
            "request_digest": request["request_digest"],
            "state_stamp": stamp,
            "error": error,
            "observed_monotonic_ns": time.monotonic_ns(),
            "actuation": None,
            "side_effects": False,
        }
        terminal = {**body, "terminal_digest": _terminal_digest(body)}
        inflight.mkdir(parents=True, exist_ok=True)
        inflight_path = inflight / request_path.name
        try:
            os.replace(request_path, inflight_path)
        except FileNotFoundError:
            # A duplicate scan can race only with process-local publication;
            # the already queued observation remains authoritative.
            continue
        writer.submit(
            terminal_path=terminal_path,
            inflight_path=inflight_path,
            terminal=terminal,
        )
        records.append(terminal)
    # If the batch limit was reached, force another bounded pending scan.  In
    # the ordinary case, remember the notification observed *before* scanning.
    # A producer that races this scan publishes a different name and is seen
    # at the next safe point.
    if len(records) >= limit:
        scan_state["notification_key"] = None
    else:
        scan_state["notification_key"] = notification_key
    return tuple(records)


def cleanup_cmm_state_protocol(ipc_name: str) -> tuple[str, ...]:
    """Remove only one validated, stopped component's state-stamp journals."""

    name = _safe_ipc_name(ipc_name)
    base = _journal_dir() / f"kvcached_ame_state_stamp_{name}"
    removed = []
    if not base.is_dir():
        return ()
    notification_path = base / "pending-notification.bin"
    with _NOTIFICATION_CHANNELS_LOCK:
        channel = _NOTIFICATION_CHANNELS.pop(str(notification_path), None)
    if channel is not None:
        channel.close()
    # Clean both the bounded pending/terminal layout and legacy flat journals.
    # The validated IPC-derived base keeps this deliberately narrower than a
    # recursive directory removal.
    for directory, suffix in (
        (base / "pending", ".request.json"),
        (base / "inflight", ".request.json"),
        (base / "terminals", ".terminal.json"),
    ):
        if directory.is_dir():
            for path in sorted(directory.iterdir()):
                if path.is_file() and path.name.endswith(suffix):
                    path.unlink()
                    removed.append(str(path))
            try:
                directory.rmdir()
                removed.append(str(directory))
            except OSError:
                pass
    for path in sorted(base.iterdir()):
        if path.is_file() and (
            path.name.endswith(".request.json")
            or path.name.endswith(".terminal.json")
            or path.name in {
                "pending-notification.bin",
                "pending-notification.json",
            }
        ):
            path.unlink()
            removed.append(str(path))
    try:
        base.rmdir()
        removed.append(str(base))
    except OSError:
        pass
    return tuple(removed)
