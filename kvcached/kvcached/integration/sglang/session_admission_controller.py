"""Capacity-aware session admission controller.

Maintains the invariant ``weighted_active_tokens − shared + buffer ≤ capacity``
by **pausing** lowest-priority sessions (their new requests are held at the
admission gate) and **resuming** them when capacity frees.  Pause/resume order
follows the same LPM + aging philosophy as the existing schedule policy, so
behaviour stays consistent with in-batch ordering.

The controller is purely additive: it never touches ``lock_ref``,
``evictable_leaves`` or the eviction strategy.  Its only effects are

  1. an admission-time veto (skip a session whose ``session_id`` is in the
     ``PAUSED`` set), and
  2. a periodic capacity reconciliation that may move sessions between
     ``ACTIVE`` / ``IDLE`` / ``PAUSED`` states.

All public entry points are no-ops when ``KVCACHED_SGLANG_ADMISSION_ENABLE``
is false.
"""

from __future__ import annotations

import collections
import dataclasses
import math
import os
import time
from typing import Any, Optional

from kvcached.integration.sglang.session_kvcache_helpers import (
    current_gpu_capacity_tokens,
)
from kvcached.utils import get_kvcached_logger

logger = get_kvcached_logger()

# ---------------------------------------------------------------------------
# Public env knobs (all B-class contract parameters)
# ---------------------------------------------------------------------------

_ADMISSION_ENABLE_ENV = "KVCACHED_SGLANG_ADMISSION_ENABLE"
_TOOL_COEFFICIENT_ENV = "KVCACHED_SGLANG_ADMISSION_TOOL_COEFFICIENT"
_BUFFER_PER_SESSION_ENV = "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION"
_TICK_EVERY_ENV = "KVCACHED_SGLANG_ADMISSION_TICK_EVERY"
_ACTIVE_SAFETY_ENV = "KVCACHED_SGLANG_ADMISSION_ACTIVE_SAFETY"
_ACTIVE_MAX_ENV = "KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX"
_HICACHE_DISCOUNT_ENV = "KVCACHED_SGLANG_ADMISSION_HICACHE_DISCOUNT"
_SUMMARY_EVERY_ENV = "KVCACHED_SGLANG_ADMISSION_SUMMARY_EVERY"
_PERIODIC_INTERVAL_S_ENV = "KVCACHED_SGLANG_ADMISSION_PERIODIC_INTERVAL_S"
_LOGICAL_TICKS_PER_S_ENV = "KVCACHED_SGLANG_ADMISSION_LOGICAL_TICKS_PER_S"
_CONTROL_WARNING_S_ENV = "KVCACHED_SGLANG_ADMISSION_CONTROL_WARNING_S"
_DEBUG_ENV = "KVCACHED_SGLANG_ADMISSION_DEBUG"
_SCHEDULE_AGING_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING"
_SCHEDULE_AGING_TAU_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING_TAU"
_SCHEDULE_AGING_GAMMA_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING_GAMMA"
_SCHEDULE_AGING_BETA_ENV = "KVCACHED_SGLANG_SCHEDULE_AGING_BETA"

_DEFAULT_TOOL_COEFFICIENT = 0.3
_DEFAULT_BUFFER_PER_SESSION = 1024
_DEFAULT_TICK_EVERY = 8
_DEFAULT_ACTIVE_SAFETY = 1.0
_DEFAULT_ACTIVE_MAX = 256
_DEFAULT_HICACHE_DISCOUNT = 0.0  # hicache tokens count at 70% vs GPU tokens
_DEFAULT_SUMMARY_EVERY = 64
_DEFAULT_LOGICAL_TICKS_PER_S = 10.0
_DEFAULT_SCHEDULE_AGING_TAU = 300.0
_DEFAULT_SCHEDULE_AGING_GAMMA = 0.5
_DEFAULT_SCHEDULE_AGING_BETA = 0.5

# ---------------------------------------------------------------------------
# Per-tree-cache attribute names
# ---------------------------------------------------------------------------

_ADMISSION_STATE_ATTR = "_kvcached_admission_state"             # dict[sid -> SessionAdmissionState]
_PAUSED_SESSIONS_ATTR = "_kvcached_admission_paused"            # OrderedDict[sid -> None]
_CROSS_SHARED_SAVINGS_ATTR = "_kvcached_admission_cross_shared_savings"  # float tokens
_TICK_COUNTER_ATTR = "_kvcached_admission_tick_counter"         # int
_EVENT_COUNTER_ATTR = "_kvcached_admission_event_counter"       # int
_HOST_CAP_ATTR = "_kvcached_admission_host_capacity"            # cached hicache pool size (tokens)
_CAP_LOGGED_ATTR = "_kvcached_admission_logged_capacity"        # last logged capacity tuple
_CAPACITY_PRESSURE_ATTR = "_kvcached_admission_capacity_pressure"
_RECLAIM_INTENT_ATTR = "_kvcached_admission_reclaim_intent"
_PERIODIC_LAST_NS_ATTR = "_kvcached_admission_periodic_last_ns"
_CONTROL_STATS_ATTR = "_kvcached_admission_control_stats"
_QUEUE_REPAIR_COUNT_ATTR = "_kvcached_admission_queue_repair_count"


def _runtime_tp_size(tree_cache: Any) -> int:
    """Return the replicated scheduler width without touching dist state."""

    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    manager = getattr(allocator, "kvcached_allocator", allocator)
    widths = [1]
    for obj, attr in (
        (tree_cache, "_kvcached_runtime_tp_size"),
        (tree_cache, "tp_world_size"),
        (manager, "_kvcached_runtime_tp_size"),
        (manager, "tp_size"),
    ):
        try:
            widths.append(int(getattr(obj, attr, 1) or 1))
        except (TypeError, ValueError):
            continue
    return max(widths)


def _tp_symmetric_mode(tree_cache: Any) -> bool:
    """Whether admission decisions must be identical across TP ranks."""

    return _runtime_tp_size(tree_cache) > 1


def _logical_ticks_per_second() -> float:
    try:
        value = float(
            os.getenv(
                _LOGICAL_TICKS_PER_S_ENV,
                str(_DEFAULT_LOGICAL_TICKS_PER_S),
            )
        )
    except (TypeError, ValueError):
        value = _DEFAULT_LOGICAL_TICKS_PER_S
    return max(0.001, value)


def _decision_time(tree_cache: Any) -> float:
    """Return a deterministic clock for admission decisions.

    A TP engine is an SPMD scheduler: every rank must produce the same batch
    before entering model collectives. Per-process wall clocks are therefore
    not valid scheduling inputs. Scheduler ticks advance at the same batch
    boundary on every rank, so TP uses a positive logical time derived from
    that counter. Single-rank engines retain the original wall-clock
    behaviour.
    """

    if not _tp_symmetric_mode(tree_cache):
        return time.monotonic()
    tick = max(0, int(getattr(tree_cache, _TICK_COUNTER_ATTR, 0) or 0))
    return float(tick + 1) / _logical_ticks_per_second()


def advance_session_clock(tree_cache: Any) -> int:
    """Advance once per scheduler boundary, including admission-disabled runs."""
    counter = int(getattr(tree_cache, _TICK_COUNTER_ATTR, 0) or 0) + 1
    setattr(tree_cache, _TICK_COUNTER_ATTR, counter)
    return counter


# ---------------------------------------------------------------------------
# State machine
# ---------------------------------------------------------------------------
#
# Three mutually exclusive states.  Membership in the ``_PAUSED_SESSIONS_ATTR``
# OrderedDict mirrors ``STATUS_PAUSED``.  The state machine is now fully
# instantaneous: swap decisions at arrival time immediately place the victim
# in PAUSED (no deferred ``marked_for_pause`` transition), and the
# admission-gate lookup key is simply paused-set membership.
#
# Invariants:
#
#   (s.status == STATUS_IDLE)    <=>   inflight_count == 0  AND  sid not in paused
#   (s.status == STATUS_ACTIVE)  <=>   inflight_count >  0  AND  sid not in paused
#   (s.status == STATUS_PAUSED)  <=>   sid in paused  (inflight_count may be 0 or >0)
#
# PAUSED with inflight > 0 = a pending request sits in SGLang's waiting_queue
#   (the admission gate refuses it each tick) OR a previously-scheduled
#   request is still finishing decode (SGLang never interrupts running reqs).
# PAUSED with inflight == 0 = "BANNED": no request in the engine, but the
#   admission gate will refuse any future arrival until the controller
#   resumes it from the paused pool.
#
# Observable: count(ACTIVE) + count(PAUSED-with-inflight) maps to SGLang's
# ``#running-req + #queue-req`` session head count; BANNED sessions have
# zero representation in the engine.

STATUS_IDLE = 0     # no inflight req, not gated
STATUS_ACTIVE = 1   # inflight_count > 0 AND not gated
STATUS_PAUSED = 2   # gated (inflight may be 0 = BANNED, or >0 = queued/decoding)


@dataclasses.dataclass
class SessionAdmissionState:
    status: int = STATUS_IDLE
    inflight_count: int = 0
    last_input_len: int = 0      # current turn's input tokens (for ema)
    last_total_tokens: int = 0   # input + output_so_far at last completion
    # Event-maintained estimate of this session's currently useful resident
    # prefix.  It is refreshed by the existing prefill/completion hooks and
    # cleared after a native PrefillAdder capacity rejection.  Resume uses it
    # only for ordering/advisory fit; native PrefillAdder remains the physical
    # safety and commit authority.
    resident_hint_tokens: int = 0
    last_completion_time: float = 0.0
    paused_since: float = 0.0
    cumulative_paused_time: float = 0.0


def _clear_paused_since(state: SessionAdmissionState, now: float) -> None:
    if state.paused_since > 0.0:
        elapsed = now - state.paused_since
        if elapsed > 0.0:
            state.cumulative_paused_time += elapsed
        state.paused_since = 0.0


# ---------------------------------------------------------------------------
# Env helpers
# ---------------------------------------------------------------------------


def _admission_enabled() -> bool:
    return os.getenv(_ADMISSION_ENABLE_ENV, "false").lower() in ("true", "1", "yes", "on")


def _admission_debug_enabled() -> bool:
    return os.getenv(_DEBUG_ENV, "false").lower() in ("true", "1", "yes", "on")


def _capacity_pressure(tree_cache: Any) -> "dict[str, dict[str, Any]]":
    """Return the private native-admission pressure registry.

    This registry is deliberately part of the existing session admission
    state machine.  It is not a second admission authority: an entry is
    created only after SGLang's native ``PrefillAdder`` rejects a concrete
    request for capacity, and is retired only after native admission commits
    that session (or the session is closed).
    """

    pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
    if pressure is None:
        pressure = {}
        setattr(tree_cache, _CAPACITY_PRESSURE_ATTR, pressure)
    return pressure


def _observe_capacity_pressure(
    row: "dict[str, Any]", capacity_tokens: int | None
) -> int:
    """Refresh one native-rejection record and return its strict shortfall.

    ``PrefillAdder`` rejects equality, so a demand of ``D`` becomes runnable
    only when native capacity is at least ``D + 1``. Keeping that exact
    predicate in the rejection record lets the CMM publish a component-local
    byte floor without re-reading CUDA state from the state-stamp path.

    An unavailable observation must not become an absorbing PAUSED state.
    Callers retry native admission in that case; native PrefillAdder remains
    the final safety authority.
    """

    demand = max(0, int(row.get("demand_tokens", 0) or 0))
    now_ns = time.monotonic_ns()
    if capacity_tokens is None:
        row["capacity_observation_valid"] = False
        row["capacity_shortfall_tokens"] = 0
        row["observed_at_monotonic_ns"] = now_ns
        return 0

    capacity = max(0, int(capacity_tokens))
    shortfall = max(0, demand - capacity + (1 if demand else 0))
    row["capacity_observation_valid"] = True
    row["observed_capacity_tokens"] = capacity
    row["capacity_shortfall_tokens"] = shortfall
    row["observed_at_monotonic_ns"] = now_ns
    return shortfall


def _physical_admission_capacity(tree_cache: Any) -> int | None:
    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    available_fn = getattr(allocator, "available_size", None)
    evictable_fn = getattr(tree_cache, "evictable_size", None)
    if not callable(available_fn) or not callable(evictable_fn):
        return None
    try:
        return max(0, int(available_fn())) + max(0, int(evictable_fn()))
    except (TypeError, ValueError):
        return None


def defer_admission_for_capacity(
    tree_cache: Any,
    session_id: Optional[str],
    demand_tokens: int,
) -> bool:
    """Feed a native capacity rejection into the original admission gate.

    Arrival accounting remains owned by :func:`update_admission_on_arrival`.
    This transition only changes the already-accounted session to ``PAUSED``
    after the native allocator declines to commit it.  Consequently the next
    scheduling cut moves it behind runnable sessions instead of globally
    stopping prefill.  The private token demand is lowered to an opaque byte
    floor by the AME CMM state adapter; it never crosses the GMM boundary.
    """

    if not _admission_enabled() or tree_cache is None or not session_id:
        return False
    sid = str(session_id)
    demand = max(0, int(demand_tokens or 0))
    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    state = _get_state(state_map, sid)
    state.status = STATUS_PAUSED
    # The prior event hint was too optimistic for the allocator state that
    # actually rejected this request.  Clear it so the next reconciliation is
    # conservative until a fresh prefill/completion observation arrives.
    state.resident_hint_tokens = 0
    if state.paused_since <= 0.0:
        state.paused_since = _decision_time(tree_cache)
    paused[sid] = None
    # A native allocation failure is stronger than a speculative retention
    # preference.  Keep only the rejected session's imminent handoff prefix
    # and yield unrelated AME soft pins before publishing capacity pressure.
    # The original admission state machine remains the sole commit authority;
    # this merely makes its next retry observe reclaimable capacity that was
    # incorrectly hidden behind optimization-only locks.
    released_semantic_scopes = 0
    try:
        from kvcached.integration.sglang.ame_semantic_retention import (
            retain_only_semantic_session_protection,
        )

        released_semantic_scopes = int(
            retain_only_semantic_session_protection(tree_cache, {sid})
        )
    except Exception:
        logger.debug(
            "semantic retention preemption on admission shortage failed",
            exc_info=True,
        )
    capacity = _physical_admission_capacity(tree_cache)
    row = {
        "demand_tokens": demand,
        "released_semantic_scope_count": released_semantic_scopes,
    }
    _observe_capacity_pressure(row, capacity)
    _capacity_pressure(tree_cache)[sid] = row
    return True


def admission_capacity_pressure(tree_cache: Any) -> dict[str, int]:
    """Return a component-private aggregate for the CMM state adapter.

    The minimum positive shortfall is the capacity increment needed to make
    *some* live blocked request runnable. This is the work-conserving floor;
    using the maximum demand would unnecessarily reserve enough capacity for
    every blocked request at once. It combines two sources owned by this same
    admission state machine:

    * an exact native PrefillAdder rejection; and
    * a proactive capacity gate that prevented such a rejection.

    The latter must be included because otherwise the CMM can safely pause
    work while publishing no service deficit, leaving the component-neutral
    GMM unable to restore progress. Request and session identities remain
    private to the CMM.
    """

    pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
    if not isinstance(pressure, dict):
        pressure = {}
    demands = [
        max(0, int(row.get("demand_tokens", 0) or 0))
        for row in pressure.values()
        if isinstance(row, dict)
    ]
    shortfalls: list[int] = []
    for row in pressure.values():
        if not isinstance(row, dict) or not bool(
            row.get("capacity_observation_valid", True)
        ):
            continue
        if "capacity_shortfall_tokens" in row:
            shortfall = max(
                0, int(row.get("capacity_shortfall_tokens", 0) or 0)
            )
        else:
            # Compatibility with a pressure row captured by an older worker
            # before this aggregate was introduced.
            demand = max(0, int(row.get("demand_tokens", 0) or 0))
            capacity = max(
                0, int(row.get("observed_capacity_tokens", 0) or 0)
            )
            shortfall = max(
                0, demand - capacity + (1 if demand else 0)
            )
        if shortfall > 0:
            shortfalls.append(shortfall)

    # A proactive PAUSED session has not reached native PrefillAdder yet, but
    # it is just as real a service-capacity deficit. Lower the smallest live
    # paused candidate through the same effective-cost equation used by
    # ``_greedy_resume``. The native allocator remains the final commit point;
    # a stale residency hint can only cause a retry, whose exact rejection
    # then replaces this advisory floor.
    proactive_blocked = 0
    state_map = getattr(tree_cache, _ADMISSION_STATE_ATTR, None)
    paused = getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None)
    if isinstance(state_map, dict) and paused:
        capacity = _device_capacity_tokens(tree_cache)
        required, _weighted, _active, _idle = _compute_required(
            tree_cache, state_map
        )
        remaining = float(capacity) - float(required)
        buffer_per = _buffer_per_session()
        for sid in paused:
            if sid in pressure:
                continue
            state = state_map.get(sid)
            if (
                state is None
                or int(getattr(state, "inflight_count", 0) or 0) <= 0
            ):
                continue
            total = max(
                0,
                int(getattr(state, "last_total_tokens", 0) or 0)
                or int(getattr(state, "last_input_len", 0) or 0),
            )
            resident = min(
                total,
                max(0, int(getattr(state, "resident_hint_tokens", 0) or 0)),
            )
            demand = max(0, total - resident) + buffer_per
            demands.append(demand)
            proactive_blocked += 1
            shortfall = max(0, int(math.ceil(float(demand) - remaining)))
            if shortfall > 0:
                shortfalls.append(shortfall)
    return {
        "blocked_session_count": len(pressure) + proactive_blocked,
        "progress_blocked_session_count": len(shortfalls),
        "maximum_demand_tokens": max(demands, default=0),
        "minimum_additional_capacity_tokens": min(shortfalls, default=0),
    }


def admission_capacity_relief_frontier(
    tree_cache: Any,
    *,
    maximum_points: int = 8,
) -> dict[str, Any]:
    """Preview bounded capacity increments through native resume semantics.

    This is a read-only CMM-private projection.  It uses the same admission
    state, ordering key, event-time residency hints, active-session ceiling,
    native-rejection predicate, and first-fit-with-skip rule as
    :func:`_greedy_resume`, but it never changes a gate or allocator.  The
    returned frontier contains no session identity and is consumed only by
    the KVCached CMM when compiling target-specific root-flow quotes; it must
    not cross the public GMM boundary.

    Each point says how many *additional* currently paused live sessions
    become admissible after adding at least the stated number of native
    capacity tokens.  A point is emitted only when the admitted count grows,
    so the frontier is monotone.  At most ``maximum_points`` log-spaced
    capacity probes are evaluated between the exact first liveness threshold
    and a full-relief upper bound; looking up the largest retained point no
    greater than a target is therefore a conservative under-estimate of
    relief, with scheduler work bounded linearly in the paused-set size.
    """

    point_limit = max(2, int(maximum_points))
    state_map = getattr(tree_cache, _ADMISSION_STATE_ATTR, None)
    paused = getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None)
    if not isinstance(state_map, dict) or not paused:
        return {
            "baseline_admissible_session_count": 0,
            "live_paused_session_count": 0,
            "available_active_slots": 0,
            "points": (),
            "complete": True,
        }

    capacity = _device_capacity_tokens(tree_cache)
    if capacity <= 0:
        return {
            "baseline_admissible_session_count": 0,
            "live_paused_session_count": 0,
            "available_active_slots": 0,
            "points": (),
            "complete": False,
        }
    required, _weighted, _active, _idle = _compute_required(
        tree_cache, state_map
    )
    baseline_remaining = float(capacity) - float(required)
    target_ceiling = _target_active(tree_cache)
    n_active = _count_active(state_map)
    available_slots = max(0, target_ceiling - n_active)
    if available_slots <= 0:
        return {
            "baseline_admissible_session_count": 0,
            "live_paused_session_count": 0,
            "available_active_slots": 0,
            "points": (),
            "complete": True,
        }

    pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
    physical_capacity = _physical_admission_capacity(tree_cache)
    rows: list[tuple[str, SessionAdmissionState, int]] = []
    max_resident = 0
    for sid in paused:
        state = state_map.get(sid)
        if state is None or int(getattr(state, "inflight_count", 0) or 0) <= 0:
            continue
        total = max(
            0,
            int(getattr(state, "last_total_tokens", 0) or 0)
            or int(getattr(state, "last_input_len", 0) or 0),
        )
        resident = min(
            total,
            max(0, int(getattr(state, "resident_hint_tokens", 0) or 0)),
        )
        max_resident = max(max_resident, resident)
        rows.append((str(sid), state, resident))
    if not rows:
        return {
            "baseline_admissible_session_count": 0,
            "live_paused_session_count": 0,
            "available_active_slots": available_slots,
            "points": (),
            "complete": True,
        }

    from kvcached.integration.sglang.session_schedule_stats import (
        get_session_stats_registry,
    )

    now = _decision_time(tree_cache)
    stats_registry = get_session_stats_registry(tree_cache)
    candidates = []
    for sid, state, resident in rows:
        key_row = _resume_key(
            tree_cache,
            sid,
            state,
            now,
            max_resident,
            stats_registry,
            resident_tokens=resident,
        )
        native_shortfall = 0
        native = pressure.get(sid) if isinstance(pressure, dict) else None
        if isinstance(native, dict) and physical_capacity is not None:
            demand = max(0, int(native.get("demand_tokens", 0) or 0))
            native_shortfall = max(
                0,
                demand - max(0, int(physical_capacity)) + (1 if demand else 0),
            )
        candidates.append((key_row, sid, native_shortfall))
    candidates.sort()

    buffer_per = _buffer_per_session()

    def simulate(additional_capacity: int) -> tuple[int, int | None]:
        remaining = baseline_remaining + float(additional_capacity)
        admitted = 0
        next_threshold: int | None = None
        for (
            _key,
            effective_cost,
            _resident,
            _missing,
            _paused_age,
            _score,
        ), _sid, native_shortfall in candidates:
            if admitted >= available_slots:
                break
            if native_shortfall > additional_capacity:
                threshold = int(native_shortfall)
                next_threshold = (
                    threshold
                    if next_threshold is None
                    else min(next_threshold, threshold)
                )
                continue
            if float(effective_cost) > remaining:
                threshold = int(
                    additional_capacity
                    + math.ceil(float(effective_cost) - remaining)
                )
                if threshold > additional_capacity:
                    next_threshold = (
                        threshold
                        if next_threshold is None
                        else min(next_threshold, threshold)
                    )
                # Preserve _greedy_resume's early stop when even the fixed
                # buffer cannot fit.  At the returned threshold this same
                # candidate is reconsidered from a fresh simulation.
                if remaining < float(buffer_per):
                    break
                continue
            remaining -= float(effective_cost)
            admitted += 1
        return admitted, next_threshold

    baseline, first_threshold = simulate(0)
    maximum_relief = min(available_slots, len(candidates))
    # A capacity increment at least this large can satisfy every candidate's
    # native threshold and the sum of all effective costs.  It is deliberately
    # conservative; evaluating it establishes one bounded endpoint without an
    # O(number_of_paused^2) exact breakpoint walk in the scheduler.
    total_effective_cost = sum(int(row[0][1]) for row in candidates)
    maximum_native_shortfall = max(
        (int(row[2]) for row in candidates), default=0
    )
    endpoint = max(
        maximum_native_shortfall,
        max(0, int(math.ceil(total_effective_cost - baseline_remaining))),
    )
    deltas: list[int] = []
    if first_threshold is not None and endpoint > 0:
        first = max(1, int(first_threshold))
        endpoint = max(first, int(endpoint))
        if first == endpoint:
            deltas = [first]
        else:
            # Log-spaced capacity probes bound scheduler work by
            # O(maximum_points * paused_sessions), while retaining the exact
            # first liveness threshold and a full-relief endpoint.
            ratio = float(endpoint) / float(first)
            deltas = sorted(
                {
                    first,
                    endpoint,
                    *(
                        int(
                            math.ceil(
                                float(first)
                                * ratio ** (float(index) / float(point_limit - 1))
                            )
                        )
                        for index in range(1, point_limit - 1)
                    ),
                }
            )

    points: list[dict[str, int]] = []
    current_admitted = baseline
    for delta in deltas:
        admitted, _next = simulate(delta)
        if admitted <= current_admitted:
            continue
        current_admitted = admitted
        points.append(
            {
                "additional_capacity_tokens": int(delta),
                "additional_admissible_session_count": (
                    current_admitted - baseline
                ),
            }
        )

    return {
        "baseline_admissible_session_count": int(baseline),
        "live_paused_session_count": len(candidates),
        "available_active_slots": int(available_slots),
        "points": tuple(points),
        "complete": current_admitted >= maximum_relief,
    }


def _bool_env(name: str) -> bool:
    return os.getenv(name, "false").lower() in ("true", "1", "yes", "on")


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default


def _schedule_aging_enabled() -> bool:
    return _bool_env(_SCHEDULE_AGING_ENV)


def _schedule_aging_tau() -> float:
    return _float_env(_SCHEDULE_AGING_TAU_ENV, _DEFAULT_SCHEDULE_AGING_TAU)


def _schedule_aging_gamma() -> float:
    return _float_env(_SCHEDULE_AGING_GAMMA_ENV, _DEFAULT_SCHEDULE_AGING_GAMMA)


def _schedule_aging_beta() -> float:
    return _float_env(_SCHEDULE_AGING_BETA_ENV, _DEFAULT_SCHEDULE_AGING_BETA)


def _tool_coefficient() -> float:
    try:
        v = float(os.getenv(_TOOL_COEFFICIENT_ENV, str(_DEFAULT_TOOL_COEFFICIENT)))
    except (ValueError, TypeError):
        return _DEFAULT_TOOL_COEFFICIENT
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _buffer_per_session() -> int:
    try:
        v = int(os.getenv(_BUFFER_PER_SESSION_ENV, str(_DEFAULT_BUFFER_PER_SESSION)))
    except (ValueError, TypeError):
        return _DEFAULT_BUFFER_PER_SESSION
    return max(0, v)


def _tick_every() -> int:
    try:
        v = int(os.getenv(_TICK_EVERY_ENV, str(_DEFAULT_TICK_EVERY)))
    except (ValueError, TypeError):
        return _DEFAULT_TICK_EVERY
    return max(1, v)


def _active_safety() -> float:
    """Capacity margin (pure fraction, [0.1, 1.0]).

    With hicache contribution built into ``_device_capacity_tokens``, the
    safety factor is back to meaning "keep this fraction of effective
    capacity free as margin".  No need to push above 1.0 — hicache is
    already credited via the α discount in the capacity formula.
    """
    try:
        v = float(os.getenv(_ACTIVE_SAFETY_ENV, str(_DEFAULT_ACTIVE_SAFETY)))
    except (ValueError, TypeError):
        return _DEFAULT_ACTIVE_SAFETY
    if v < 0.1:
        return 0.1
    if v > 1.0:
        return 1.0
    return v


def _active_max_ceiling() -> int:
    try:
        v = int(os.getenv(_ACTIVE_MAX_ENV, str(_DEFAULT_ACTIVE_MAX)))
    except (ValueError, TypeError):
        return _DEFAULT_ACTIVE_MAX
    return max(1, v)


def _hicache_discount() -> float:
    """Effective-utility discount for hicache tokens relative to GPU tokens.

    Each hicache token counts as ``α × 1`` GPU token in the capacity
    formula.  α captures the fact that hicache KV must be ``load_back``'d
    to GPU before decode (PCIe bandwidth, bounded concurrency, occasional
    miss to re-prefill).

    Typical values:
      * 0.7-0.8 for agent workloads with predictable tool-gap returns
      * 0.5-0.6 for ad-hoc chat with high session turnover
      * 0.3-0.5 for one-shot inference (hicache rarely hit)

    Clamped to [0.0, 1.0].  Set 0.0 to disable hicache credit entirely.
    """
    try:
        v = float(os.getenv(_HICACHE_DISCOUNT_ENV, str(_DEFAULT_HICACHE_DISCOUNT)))
    except (ValueError, TypeError):
        return _DEFAULT_HICACHE_DISCOUNT
    if v < 0.0:
        return 0.0
    if v > 1.0:
        return 1.0
    return v


def _summary_every() -> int:
    try:
        v = int(os.getenv(_SUMMARY_EVERY_ENV, str(_DEFAULT_SUMMARY_EVERY)))
    except (ValueError, TypeError):
        return _DEFAULT_SUMMARY_EVERY
    return max(1, v)


def _nonnegative_seconds(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (ValueError, TypeError):
        return default
    return value if value >= 0.0 else default


# ---------------------------------------------------------------------------
# Tree-cache attribute access helpers
# ---------------------------------------------------------------------------


def _get_state_map(tree_cache: Any) -> "dict[str, SessionAdmissionState]":
    state_map = getattr(tree_cache, _ADMISSION_STATE_ATTR, None)
    if state_map is None:
        state_map = {}
        setattr(tree_cache, _ADMISSION_STATE_ATTR, state_map)
    return state_map


def _get_paused_set(tree_cache: Any) -> "collections.OrderedDict":
    paused = getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None)
    if paused is None:
        paused = collections.OrderedDict()
        setattr(tree_cache, _PAUSED_SESSIONS_ATTR, paused)
    return paused


def _gpu_capacity_tokens(tree_cache: Any) -> int:
    """Current raw GPU KV pool size in tokens (per-TP).

    Uses the dynamic kvcached allocator limit instead of SGLang's static
    allocator size, so shrink/expand events are visible to pause/resume.
    """
    physical = current_gpu_capacity_tokens(tree_cache)
    intent = getattr(tree_cache, _RECLAIM_INTENT_ATTR, None)
    if not isinstance(intent, dict):
        return physical
    expires_ns = int(intent.get("expires_at_monotonic_ns", 0) or 0)
    if expires_ns <= time.monotonic_ns():
        try:
            delattr(tree_cache, _RECLAIM_INTENT_ATTR)
        except AttributeError:
            pass
        return physical
    target_bytes = max(0, int(intent.get("target_budget_bytes", 0) or 0))
    allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    native = getattr(allocator, "kvcached_allocator", None)
    block_bytes = int(getattr(native, "block_mem_size", 0) or 0)
    token_block_size = int(getattr(allocator, "page_size", 1) or 1)
    if target_bytes <= 0 or block_bytes <= 0 or token_block_size <= 0:
        return physical
    intent_tokens = (target_bytes // block_bytes) * token_block_size
    if bool(getattr(native, "reserve_null_block", False)):
        intent_tokens = max(0, intent_tokens - token_block_size)
    return min(physical, intent_tokens)


def set_admission_reclaim_intent(
    tree_cache: Any,
    *,
    target_budget_bytes: int | None,
    expires_at_monotonic_ns: int = 0,
    decision_id: str = "",
) -> None:
    """Apply an opaque, leased admission ceiling without resizing memory.

    The ceiling only prevents the CMM from replenishing a donor while its
    already-admitted work drains.  It never retracts running work, changes
    the physical KV budget, or credits bytes to another component.
    """

    if target_budget_bytes is None:
        try:
            delattr(tree_cache, _RECLAIM_INTENT_ATTR)
        except AttributeError:
            pass
        return
    target = int(target_budget_bytes)
    expires = int(expires_at_monotonic_ns)
    if target <= 0 or expires <= time.monotonic_ns():
        raise ValueError("active reclaim intent must be positive and unexpired")
    setattr(
        tree_cache,
        _RECLAIM_INTENT_ATTR,
        {
            "target_budget_bytes": target,
            "expires_at_monotonic_ns": expires,
            "decision_id": str(decision_id),
        },
    )


def admission_reclaim_intent(tree_cache: Any) -> dict[str, Any] | None:
    """Return the active component-private drain intent for CMM stamping."""

    intent = getattr(tree_cache, _RECLAIM_INTENT_ATTR, None)
    if not isinstance(intent, dict):
        return None
    if int(intent.get("expires_at_monotonic_ns", 0) or 0) <= time.monotonic_ns():
        set_admission_reclaim_intent(tree_cache, target_budget_bytes=None)
        return None
    return dict(intent)


def _host_capacity_tokens(tree_cache: Any) -> int:
    """Raw hicache (host tier) KV pool size in tokens (per-TP).

    Returns 0 when hicache isn't enabled (plain RadixCache, or
    ``enable_hierarchical_cache=False``).
    """
    cached = getattr(tree_cache, _HOST_CAP_ATTR, None)
    if cached is not None:
        return cached
    host_pool = getattr(tree_cache, "token_to_kv_pool_host", None)
    if host_pool is None:
        setattr(tree_cache, _HOST_CAP_ATTR, 0)
        return 0
    cap = int(getattr(host_pool, "size", 0) or 0)
    setattr(tree_cache, _HOST_CAP_ATTR, cap)
    return cap


def _device_capacity_tokens(tree_cache: Any) -> int:
    """Effective capacity: ``gpu_tokens + α × hicache_tokens``.

    α (the hicache discount) reflects that a hicache token is worth a
    fraction of a GPU token for admission purposes — it must be
    ``load_back``'d to GPU before decode can use it, costing PCIe time.
    See ``_hicache_discount`` for typical α values.

    The breakdown is logged whenever it changes so operators can verify the
    capacity the controller is working with after shrink/expand events.
    """
    gpu = _gpu_capacity_tokens(tree_cache)
    host = _host_capacity_tokens(tree_cache)
    alpha = _hicache_discount()
    effective = gpu + int(alpha * host)
    cap_sig = (gpu, host, alpha, effective)
    if gpu > 0 and getattr(tree_cache, _CAP_LOGGED_ATTR, None) != cap_sig:
        setattr(tree_cache, _CAP_LOGGED_ATTR, cap_sig)
        logger.info(
            "admission capacity: gpu=%d + %.2f × host(%d) = %d effective tokens",
            gpu, alpha, host, effective,
        )
    return effective


def _get_state(state_map: "dict[str, SessionAdmissionState]", session_id: str) -> SessionAdmissionState:
    state = state_map.get(session_id)
    if state is None:
        state = SessionAdmissionState()
        state_map[session_id] = state
    return state


def _target_active(tree_cache: Any) -> int:
    """Hard ceiling on concurrently ACTIVE sessions.

    With the required-based admission gate in place (real demand is tracked
    via ``_compute_required`` using precise cross-session dedup savings),
    the formerly elaborate ``ema_input × (1 − shared_cap)`` heuristic is no
    longer necessary — capacity pressure is enforced directly by the
    ``required > capacity × safety`` check at arrival time.

    ``_target_active`` now returns only the coarse ``ACTIVE_MAX`` ceiling,
    which exists purely to bound state_map growth (and to give
    ``_greedy_resume`` an ACTIVE-count stop condition as a belt-and-
    suspenders safety).  Default ACTIVE_MAX=256 is high enough that it
    rarely binds in practice.
    """
    return _active_max_ceiling()


def _count_active(state_map: "dict[str, SessionAdmissionState]") -> int:
    """Count sessions currently in STATUS_ACTIVE.

    Since ``status == STATUS_PAUSED`` and membership in ``paused`` are kept
    strictly in sync, we don't need to cross-check the paused dict here.
    """
    return sum(1 for s in state_map.values() if s.status == STATUS_ACTIVE)


def _count_paused(state_map: "dict[str, SessionAdmissionState]") -> int:
    return sum(1 for s in state_map.values() if s.status == STATUS_PAUSED)


def _session_resident_tokens(tree_cache: Any, session_id: str) -> int:
    """Sum of tokens that are still device-resident on this session's
    prefix path.

    Uses the ``session_to_nodes`` registry populated by
    ``session_kvcache_helpers.register_session_on_path`` — a WeakSet of the
    radix-tree nodes on the session's most recent prefix path.  A node whose
    ``value`` has been dropped (evicted to host or freed) is skipped, so the
    sum reflects the *current* device-resident portion of the session's
    prefix — exactly what ``_greedy_resume`` needs to estimate re-prefill
    cost at resume time.

    Returns 0 when the registry doesn't exist (e.g. cache.disable=True path)
    or the session has no tracked nodes.
    """
    registry = getattr(tree_cache, "session_to_nodes", None)
    if not registry:
        return 0
    nodes = registry.get(session_id)
    if not nodes:
        return 0
    total = 0
    for node in list(nodes):  # snapshot WeakSet — iteration-safe
        if getattr(node, "value", None) is None:
            continue
        key = getattr(node, "key", None)
        if key:
            total += len(key)
    return total


def _refresh_cross_session_savings(
    tree_cache: Any,
    state_map: "dict[str, SessionAdmissionState]",
) -> float:
    """Compute precise cross-session storage savings from the radix tree's
    live ``node.session_ids`` metadata.

    A node is cross-session shared when **two or more sessions that currently
    contribute to ``required``** have that node on their prefix path.  The
    storage savings from a shared node are

        (sum_of_weights − max_weight) × key_len

    where weights come from ``_idle_weight`` for IDLE sessions (1.0 inside
    ``T_protect``, exponentially decaying toward ``tool_coef`` outside it)
    and 1.0 for ACTIVE sessions.  PAUSED / BANNED sessions are excluded
    entirely — they already sit out of the ``required`` computation and
    their paths (if still resident) are fair game for eviction.

    Intuition for the formula: the radix tree physically stores the block
    once.  The "most-hungry" session among the sharers effectively "owns"
    that block's footprint (if it were alone, it would allocate this much);
    the other (weighted) sharers would each independently allocate
    ``w × key_len`` but are instead riding on the shared copy.

    Result is cached on ``tree_cache._CROSS_SHARED_SAVINGS_ATTR`` so the
    fast path (``_compute_required``) can read it in O(1).  Called
    periodically from ``periodic_admission_check`` — the freshness lag is
    ``tick_every × scheduler_tick_interval`` (a few hundred ms), which is
    well within admission decision tolerance.

    Returns the freshly computed savings (also written to the cache attr).
    """
    # Local import to avoid circularity.
    from kvcached.integration.sglang.session_schedule_stats import (
        get_protection_window,
    )

    registry = getattr(tree_cache, "session_to_nodes", None)
    if not registry:
        setattr(tree_cache, _CROSS_SHARED_SAVINGS_ATTR, 0.0)
        return 0.0

    t_protect = get_protection_window(tree_cache)
    tool_coef = _tool_coefficient()
    now = _decision_time(tree_cache)

    # Build per-session weight map, only for sessions that count toward
    # ``required`` (ACTIVE + IDLE; PAUSED excluded).
    weighted_sids: "dict[str, float]" = {}
    for sid, state in state_map.items():
        if state.status == STATUS_ACTIVE:
            weighted_sids[sid] = 1.0
        elif state.status == STATUS_IDLE:
            weighted_sids[sid] = _idle_weight(state, now, t_protect, tool_coef)
        # STATUS_PAUSED: skipped

    if len(weighted_sids) < 2:
        setattr(tree_cache, _CROSS_SHARED_SAVINGS_ATTR, 0.0)
        return 0.0

    total_savings = 0.0
    seen_nodes: set = set()

    for sid in weighted_sids:
        nodes = registry.get(sid)
        if not nodes:
            continue
        for node in list(nodes):  # snapshot; weakset iteration-safe
            nid = id(node)
            if nid in seen_nodes:
                continue
            seen_nodes.add(nid)
            # Evicted nodes (value==None) don't contribute to device storage
            # and thus have no dedup savings to account for.
            if getattr(node, "value", None) is None:
                continue
            key = getattr(node, "key", None)
            if not key:
                continue
            node_sess_ids = getattr(node, "session_ids", None)
            if not node_sess_ids:
                continue
            # Intersect with "currently-counted" sessions.  Stale entries in
            # ``node.session_ids`` for closed / PAUSED sessions drop out.
            sharer_count = 0
            total_w = 0.0
            max_w = 0.0
            for sharer in node_sess_ids:
                weight = weighted_sids.get(sharer)
                if weight is None:
                    continue
                sharer_count += 1
                total_w += weight
                if weight > max_w:
                    max_w = weight
            if sharer_count < 2:
                continue
            total_savings += (total_w - max_w) * float(len(key))

    setattr(tree_cache, _CROSS_SHARED_SAVINGS_ATTR, total_savings)
    return total_savings


def _idle_weight(
    state: "SessionAdmissionState",
    now: float,
    t_protect: Optional[float],
    tool_coef: float,
) -> float:
    """Weight for an IDLE session in the capacity formula.

    Piecewise: **flat 1.0 inside the protection window, exponential decay
    toward ``tool_coef`` outside it.**  Continuous at the boundary.

        elapsed ≤ t_protect  →  w = 1.0
        elapsed >  t_protect →  w = tool_coef
                                   + (1 − tool_coef) · exp(−(elapsed − t_protect) / τ)

    with ``τ = t_protect`` (the P75-sized decay scale is derived from the
    same observed-gap distribution — a session that overshoots P75 by one
    more P75-width has its non-floor share roughly halved).  As
    ``elapsed → ∞`` the weight asymptotes to ``tool_coef``.

    Rationale:
      * Inside the window, the session is still in its "typical" tool gap,
        so the controller behaves exactly as before (full protection).
      * Outside the window, the old binary switch crashed the weight from
        1.0 to ``tool_coef`` (a ~0.7 drop for the default) and punished
        sessions whose tool ran only slightly over P75 as harshly as ones
        that ran minutes over.  The exponential gives them a soft landing
        that still asymptotes to the same floor.

    Fallbacks:
      * ``t_protect`` is None or ≤ 0 (cold start, <8 samples) →
        return ``tool_coef`` immediately — no data to decide protection.
      * Session has never completed (``last_completion_time ≤ 0``) →
        same fallback; it has no meaningful "gap" yet.
    """
    if t_protect is None or t_protect <= 0.0:
        return tool_coef
    if state.last_completion_time <= 0.0:
        return tool_coef
    elapsed = now - state.last_completion_time
    if elapsed <= t_protect:
        return 1.0
    # Past the window — smooth exponential decay from 1.0 toward tool_coef.
    # τ = t_protect ties the decay scale to the observed gap distribution;
    # after one additional window-width, the above-floor component shrinks
    # to 1/e ≈ 0.37 of its initial value.
    overshoot = elapsed - t_protect
    return tool_coef + (1.0 - tool_coef) * math.exp(-overshoot / t_protect)


def _maybe_log_summary(tree_cache: Any, state_map: "dict[str, SessionAdmissionState]",
                       paused: "collections.OrderedDict") -> None:
    counter = int(getattr(tree_cache, _EVENT_COUNTER_ATTR, 0) or 0) + 1
    setattr(tree_cache, _EVENT_COUNTER_ATTR, counter)
    if counter % _summary_every() != 0:
        return
    required, _weighted, n_active, n_idle = _compute_required(tree_cache, state_map)
    n_paused = _count_paused(state_map)
    n_paused_with = sum(
        1 for s in state_map.values()
        if s.status == STATUS_PAUSED and s.inflight_count > 0
    )
    if n_active > 0 or n_paused > 0:
        gpu_cap = _gpu_capacity_tokens(tree_cache)
        host_cap = _host_capacity_tokens(tree_cache)
        effective_cap = _device_capacity_tokens(tree_cache)
        alpha = _hicache_discount()
        target = _target_active(tree_cache)
        cross_shared = float(getattr(tree_cache, _CROSS_SHARED_SAVINGS_ATTR, 0.0) or 0.0)
        logger.info(
            "admission_summary active=%d idle=%d paused=%d(+%dbanned) "
            "required=%.0f/cap=%d(gpu=%d+%.2f*host=%d) target=%d cross_shared=%.0f",
            n_active,
            n_idle,
            n_paused_with,
            n_paused - n_paused_with,
            required,
            effective_cap,
            gpu_cap,
            alpha,
            host_cap,
            target,
            cross_shared,
        )


# ---------------------------------------------------------------------------
# Capacity arithmetic
# ---------------------------------------------------------------------------


def _compute_required(
    tree_cache: Any,
    state_map: "dict[str, SessionAdmissionState]",
) -> "tuple[float, float, int, int]":
    """Return ``(required, weighted, n_active, n_idle)``.

    Only ACTIVE and IDLE sessions contribute to ``required``.  PAUSED
    sessions are explicitly excluded because admission has already refused
    their pending requests — their demand isn't "locked in", and their
    on-device KV (if any) is fair game for eviction.

    * ACTIVE sessions count at weight 1.0 × ``last_total_tokens``.
    * IDLE sessions use a **time-dependent weight** via ``_idle_weight``:
      freshly-completed sessions count at 1.0 inside ``T_protect``, then
      decay exponentially toward ``tool_coef`` (scale τ = T_protect).

    ``shared`` is the **precise cross-session dedup savings** computed by
    ``_refresh_cross_session_savings`` (called periodically) and cached on
    ``tree_cache``.  Replaces the old ``shared_ema × weighted`` heuristic,
    which conflated within-session cache reuse (compute-only, no storage
    saving) with true cross-session dedup.  Bounded by ``weighted`` so
    ``required`` cannot go negative.
    """
    # Local import to avoid a module-load cycle.
    from kvcached.integration.sglang.session_schedule_stats import (
        get_protection_window,
    )

    tool_coef = _tool_coefficient()
    buffer_per = _buffer_per_session()
    t_protect = get_protection_window(tree_cache)
    now = _decision_time(tree_cache)

    active_tok = 0
    idle_weighted = 0.0
    n_active = 0
    n_idle = 0
    for state in state_map.values():
        size = int(getattr(state, "last_total_tokens", 0) or 0) or int(
            getattr(state, "last_input_len", 0) or 0
        )
        status = int(getattr(state, "status", STATUS_IDLE))
        if status == STATUS_ACTIVE:
            active_tok += size
            n_active += 1
        elif status == STATUS_IDLE:
            w = _idle_weight(state, now, t_protect, tool_coef)
            idle_weighted += w * float(size)
            n_idle += 1
        # STATUS_PAUSED: skipped — gated, not accounted.

    weighted = float(active_tok) + idle_weighted
    # Cross-session dedup savings — precisely measured from live
    # ``node.session_ids`` intersections, not derived from compute cache-hit
    # rate.  The refresh loop keeps this ~K ticks fresh.
    shared = float(getattr(tree_cache, _CROSS_SHARED_SAVINGS_ATTR, 0.0) or 0.0)
    if shared > weighted:
        shared = weighted  # clamp, can't save more than we demand
    if shared < 0.0:
        shared = 0.0

    buffer = min(float(n_active + n_idle) * float(buffer_per), 20480.0)
    required = weighted - shared + buffer
    return required, weighted, n_active, n_idle


# ---------------------------------------------------------------------------
# Pause / resume primitives
# ---------------------------------------------------------------------------


def _pause_score(state: SessionAdmissionState, now: float) -> float:
    """Lower → preferred pause victim.  Currently unused (kept for future use)."""
    last_seen = state.last_completion_time
    if last_seen <= 0.0:
        return -math.inf
    return -(now - last_seen)


def _resume_key(
    tree_cache: Any,
    sid: str,
    state: SessionAdmissionState,
    now: float,
    max_resident_tokens: int,
    stats_registry: Any,
    resident_tokens: int | None = None,
) -> "tuple[tuple[int, float, int, float], int, int, int, float, float]":
    """Sort key and accounting values for resume ordering.

    Returns ``(key, effective_cost, resident, missing, paused_age, score)``.
    The key is ascending:

      * tier 0 = has completed at least once before (REASONING + BANNED
        merged — both have warm cache history, only differ in whether a
        pending request exists right now).
      * tier 1 = NEW — first-ever request, no completion history yet.

      * effective_cost = ``max(last_total_tokens − resident_tokens, 0) +
        buffer_per_session`` — the number of tokens that would need to be
        re-prefilled on resume, plus fixed buffer.  A session whose KV is
        still fully device-resident has cost ≈ buffer (resume is nearly
        free); one whose prefix has been evicted has cost ≈
        last_total_tokens (must re-prefill from scratch).

      * score = resident_tokens + scheduler-style aging bonus.  This mirrors
        the session scheduler's LPM+aging policy, with ``resident_tokens`` as
        the resume-side prefix length.  Capacity fit still uses
        ``effective_cost``; aging only decides which fit candidate goes first.
    """
    last_completion_time = float(
        getattr(state, "last_completion_time", 0.0) or 0.0
    )
    has_run_before = last_completion_time > 0.0
    tier = 0 if has_run_before else 1
    total = int(getattr(state, "last_total_tokens", 0) or 0) or int(
        getattr(state, "last_input_len", 0) or 0
    )
    resident = (
        _session_resident_tokens(tree_cache, sid)
        if resident_tokens is None
        else max(0, int(resident_tokens))
    )
    re_prefill = total - resident
    if re_prefill < 0:
        re_prefill = 0
    effective = re_prefill + _buffer_per_session()

    paused_since = float(getattr(state, "paused_since", 0.0) or 0.0) or now
    paused_age = now - paused_since
    if paused_age < 0.0:
        paused_age = 0.0
    paused_age += max(
        0.0, float(getattr(state, "cumulative_paused_time", 0.0) or 0.0)
    )

    score = float(resident)
    if _schedule_aging_enabled():
        tau = _schedule_aging_tau()
        gamma = _schedule_aging_gamma()
        beta = _schedule_aging_beta()
        amplitude = gamma * float(max_resident_tokens)
        if tau > 0.0 and amplitude > 0.0:
            tau_eff = tau
            stats = stats_registry.get(sid) if stats_registry is not None else None
            if stats is not None and getattr(stats, "request_count", 0) > 0:
                tau_eff = tau * (
                    1.0 + beta * math.log(1.0 + float(stats.request_count))
                )
            if tau_eff > 0.0:
                score += amplitude * (1.0 - math.exp(-paused_age / tau_eff))

    key = (tier, -score, int(effective), -paused_age)
    return (key, int(effective), int(resident), int(re_prefill), paused_age, score)


def _greedy_resume(tree_cache: Any, exclude_sid: Optional[str] = None) -> int:
    """Resume PAUSED sessions in tier-then-effective-cost order.

    Ordering:
      * tier 0 (has completed at least once) before tier 1 (NEW)
      * within tier: scheduler-style LPM+aging using device-resident prefix
        length as the prefix signal.  Real capacity fit still uses
        ``effective_cost`` and skips candidates that do not fit ``remaining``.

    Placement is first-fit-with-skip (single backend; TA's BFD reduces to
    this when there's only one placement target).

    Resume transitions:
      PAUSED with inflight > 0  →  ACTIVE  (gate opens; req flows through)
      PAUSED with inflight == 0 remains BANNED because there is no live work
      to resume.  A later arrival increments the count; waiting-queue
      reconciliation repairs the exceptional case where live work was
      under-counted by a non-terminal runtime event.
    """
    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    if not paused:
        return 0
    capacity = _device_capacity_tokens(tree_cache)
    if capacity <= 0:
        return 0

    required, _w, _na, _ni = _compute_required(tree_cache, state_map)
    remaining = capacity - required

    now = _decision_time(tree_cache)
    buffer_per = _buffer_per_session()
    target_ceiling = _target_active(tree_cache)
    n_active_now = _count_active(state_map)
    capacity_pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
    physical_capacity = _physical_admission_capacity(tree_cache)

    # Conservative O(number-of-sessions) fast path.  If every runnable
    # paused session fits even when none of its prefix is resident, radix-path
    # inspection cannot change either the admitted set or safety.  This case
    # is common immediately after a GMM expansion and used to be expensive:
    # the scheduler walked every paused session's WeakSet path only to reopen
    # all of them.
    #
    # Native PrefillAdder remains the final commit point.  A session carrying
    # a concrete native capacity rejection is excluded until that exact
    # demand fits the current physical capacity, as in the cache-aware path.
    fast_candidates: list[tuple[str, SessionAdmissionState, int]] = []
    conservative_cost = 0
    for sid in paused:
        if exclude_sid is not None and sid == exclude_sid:
            continue
        state = state_map.get(sid)
        if state is None or state.inflight_count == 0:
            continue
        pressure = (
            capacity_pressure.get(sid)
            if isinstance(capacity_pressure, dict)
            else None
        )
        if isinstance(pressure, dict):
            shortfall = _observe_capacity_pressure(
                pressure, physical_capacity
            )
            if shortfall > 0:
                continue
        total = state.last_total_tokens or state.last_input_len
        cost = max(0, int(total)) + buffer_per
        fast_candidates.append((sid, state, cost))
        conservative_cost += cost
    available_slots = max(0, target_ceiling - n_active_now)
    if (
        fast_candidates
        and len(fast_candidates) <= available_slots
        and conservative_cost <= remaining
    ):
        # Deterministic order helps diagnostics; every candidate is admitted
        # in this branch, so it cannot affect policy outcome.
        fast_candidates.sort(
            key=lambda item: (
                0 if item[1].last_completion_time > 0.0 else 1,
                item[2],
                item[1].paused_since,
                item[0],
            )
        )
        for sid, state, cost in fast_candidates:
            del paused[sid]
            state.status = STATUS_ACTIVE
            _clear_paused_since(state, now)
            remaining -= cost
            n_active_now += 1
            if _admission_debug_enabled():
                logger.debug(
                    "admission PAUSED→ACTIVE sid=%s conservative_cost=%d "
                    "remaining=%.0f fast_path=true",
                    sid,
                    cost,
                    remaining,
                )
        return len(fast_candidates)

    resident_by_sid: "dict[str, int]" = {}
    max_resident = 0
    max_total = 0
    for sid, state, _cost in fast_candidates:
        total = max(0, int(state.last_total_tokens or state.last_input_len))
        if total > max_total:
            max_total = total
        resident = min(total, max(0, int(state.resident_hint_tokens)))
        resident_by_sid[sid] = resident
        if resident > max_resident:
            max_resident = resident
    aging_scale = max_resident if max_resident > 0 else max_total
    from kvcached.integration.sglang.session_schedule_stats import (
        get_session_stats_registry,
    )

    stats_registry = get_session_stats_registry(tree_cache)
    candidates = []
    for sid in resident_by_sid:
        state = state_map.get(sid)
        if state is None:
            continue
        candidates.append(
            (
                _resume_key(
                    tree_cache,
                    sid,
                    state,
                    now,
                    aging_scale,
                    stats_registry,
                    resident_tokens=resident_by_sid[sid],
                ),
                sid,
            )
        )
    candidates.sort()  # ascending (tier, -aged_prefix_score, cost, -age)

    resumed = 0
    for (key, effective_cost, resident, missing, paused_age, score), sid in candidates:
        state = state_map.get(sid)
        if state is None:
            continue

        # A session rejected by native PrefillAdder is reopened only when the
        # concrete allocation that failed can now fit.  The ordinary weighted
        # admission equation remains the policy; this is its dynamic-budget
        # commit condition and prevents pause/resume oscillation while GMM is
        # still applying a larger component budget.
        pressure = (
            capacity_pressure.get(sid)
            if isinstance(capacity_pressure, dict)
            else None
        )
        if isinstance(pressure, dict):
            shortfall = _observe_capacity_pressure(
                pressure, physical_capacity
            )
            if shortfall > 0:
                continue

        # Active resume: consumes re-prefill cost + buffer.
        if n_active_now >= target_ceiling:
            break
        if effective_cost > remaining and remaining < buffer_per:
            break
        if effective_cost > remaining:
            continue
        del paused[sid]
        state.status = STATUS_ACTIVE
        _clear_paused_since(state, now)
        remaining -= effective_cost
        resumed += 1
        n_active_now += 1
        if _admission_debug_enabled():
            logger.debug(
                "admission PAUSED→ACTIVE sid=%s size=%d cost=%d resident=%d "
                "missing=%d age=%.1f score=%.0f remaining=%.0f tier=%d",
                sid,
                state.last_total_tokens,
                effective_cost,
                resident,
                missing,
                paused_age,
                score,
                remaining,
                key[0],
            )
    return resumed


def reconcile_admission_with_waiting_queue(
    tree_cache: Any,
    waiting_queue: Any,
) -> int:
    """Repair admission under-counts from SGLang's authoritative queue.

    ``inflight_count`` represents running plus queued requests.  It is
    normally maintained by request-arrival and request-completion events, but
    a preempted request is released from its decode batch and put back in the
    waiting queue without completing.  If a version-specific retraction path
    accidentally emits a completion callback, a live PAUSED request can look
    like a BANNED session (``inflight_count == 0``).  The admission gate then
    hides that request from native scheduling forever.

    SGLang's waiting queue is the local CMM's authoritative evidence that at
    least one request for a session is still live.  Reconciliation only raises
    an under-count; it never lowers the count because running requests are not
    represented in ``waiting_queue``.  A repaired PAUSED session is fed back
    through the ordinary capacity-aware resume policy, so this is a liveness
    repair rather than a second admission authority.
    """

    if not _admission_enabled() or tree_cache is None or waiting_queue is None:
        return 0

    pending_by_session: dict[str, int] = {}
    try:
        requests = tuple(waiting_queue)
    except TypeError:
        return 0
    for req in requests:
        sid = getattr(req, "session_id", None)
        if not sid:
            continue
        sid = str(sid)
        pending_by_session[sid] = pending_by_session.get(sid, 0) + 1
    if not pending_by_session:
        return 0

    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    repaired = 0
    repaired_sids: list[str] = []
    for sid, pending_count in pending_by_session.items():
        state = state_map.get(sid)
        if state is None:
            # Arrival accounting should have created this row.  Preserve the
            # existing gate if present; otherwise let native scheduling own
            # admission as it did before the optional controller existed.
            state = SessionAdmissionState(
                status=(STATUS_PAUSED if sid in paused else STATUS_ACTIVE),
                inflight_count=pending_count,
            )
            state_map[sid] = state
            repaired += 1
            repaired_sids.append(sid)
            continue
        if state.inflight_count >= pending_count:
            continue
        state.inflight_count = pending_count
        if sid in paused:
            state.status = STATUS_PAUSED
            if state.paused_since <= 0.0:
                state.paused_since = _decision_time(tree_cache)
        repaired += 1
        repaired_sids.append(sid)

    if repaired <= 0:
        return 0

    repair_count = int(getattr(tree_cache, _QUEUE_REPAIR_COUNT_ATTR, 0) or 0) + repaired
    setattr(tree_cache, _QUEUE_REPAIR_COUNT_ATTR, repair_count)
    # This path should be exceptional.  Log the first aggregate repair and
    # powers of two without creating a new scheduler-log bottleneck.
    if repair_count == repaired or repair_count & (repair_count - 1) == 0:
        logger.warning(
            "[session-admission-liveness] repaired waiting-queue inflight "
            "accounting sessions=%s total_repairs=%d",
            sorted(repaired_sids),
            repair_count,
        )

    # Do not wait for another periodic interval: the repaired request has
    # already spent at least one scheduler cut behind a stale gate.
    _greedy_resume(tree_cache)
    return repaired


def _find_smallest_victim(
    state_map: "dict[str, SessionAdmissionState]",
    new_sid: str,
    new_total_tokens: int,
) -> Optional[str]:
    """Pick the smallest non-paused session, by ``last_total_tokens``,
    strictly smaller than the new arrival.  Candidates include both ACTIVE
    and IDLE sessions — no tier separation:

      * IDLE victim → no decode to wait on; gate just bans future arrivals.
      * ACTIVE victim → SGLang continues any in-flight req to completion;
        gate immediately blocks future arrivals and any queued (not-yet-
        scheduled) req on the same session.

    Returns ``None`` if no candidate is strictly smaller than the new
    arrival — in that case the caller pauses the new arrival itself.
    """
    victim_sid: Optional[str] = None
    best_key: tuple[float, int, str] | None = None
    aging_enabled = _schedule_aging_enabled()
    tau = _schedule_aging_tau() if aging_enabled else 0.0
    gamma = _schedule_aging_gamma() if aging_enabled else 0.0
    max_size = max(
        [int(new_total_tokens)]
        + [
            int(s.last_total_tokens or s.last_input_len or 0)
            for s in state_map.values()
        ]
    )
    for sid, state in state_map.items():
        if sid == new_sid:
            continue
        if state.status != STATUS_ACTIVE and state.status != STATUS_IDLE:
            continue
        # Use last_total_tokens for sizing — it reflects actual KV footprint
        # (prefill + decode).  Fallback to last_input_len for sessions not
        # yet completed.
        size = int(state.last_total_tokens or state.last_input_len or 0)
        if size >= new_total_tokens:
            continue
        # Credit cumulative prior pause time so a small multi-turn session
        # that already waited out a pause is not repeatedly re-victimized on
        # every subsequent turn.
        effective_size = float(size)
        cum_paused = max(
            0.0, float(getattr(state, "cumulative_paused_time", 0.0) or 0.0)
        )
        if cum_paused > 0.0 and aging_enabled and tau > 0.0 and gamma > 0.0:
            effective_size += (
                gamma * float(max_size) * (1.0 - math.exp(-cum_paused / tau))
            )
        if effective_size >= float(new_total_tokens):
            continue
        # Dict insertion order can differ after concurrent arrivals.  Include
        # the opaque session id in the tie-break so all TP ranks make the same
        # local-CMM decision without communicating or exposing it to GMM.
        key = (effective_size, size, str(sid))
        if best_key is None or key < best_key:
            best_key = key
            victim_sid = sid
    return victim_sid


# ---------------------------------------------------------------------------
# Public entry points (called from the patches)
# ---------------------------------------------------------------------------


def update_admission_on_arrival(
    tree_cache: Any,
    session_id: Optional[str],
    input_len: int,
) -> bool:
    """Arrival handler.  Returns True when the session is PAUSED after.

    Every arrival bumps ``inflight_count``.  Status decision:

    ==========  ====================================================================
    Prior       Decision
    ==========  ====================================================================
    PAUSED      → PAUSED  (pipelined on a gated session; admission gate holds it)
    ACTIVE      → ACTIVE  (pipelined; no transition)
    IDLE        over = (n_active+1 > target)
                       OR (required_now + new_demand > capacity × safety)
                if not over:
                    → ACTIVE
                else:
                    victim := smallest non-paused session strictly smaller
                              than this arrival (ACTIVE ∪ IDLE candidates)
                    if victim found:
                        victim → PAUSED **immediately** (status flip + paused dict)
                          - decoding victim: SGLang continues until completion,
                            then inflight→0 → BANNED state
                          - waiting-queue victim: gate refuses next add_one_req
                          - IDLE victim: no in-flight req; gates future arrivals
                        new arrival → ACTIVE
                    else:
                        → PAUSED  (new arrival itself is gated)
    ==========  ====================================================================

    Sizing is by ``last_total_tokens`` (input + output_so_far), reflecting
    real device KV footprint rather than just prefill input.

    ``new_demand`` in the capacity check is the **transition increment**
    ``new_total − w_idle × old_size``, not the full footprint.  This avoids
    double-counting a warm-returning IDLE session: the session's IDLE
    baseline ``w_idle × old_size`` is already inside ``required_now``, so
    the arrival only charges for what moving to ACTIVE actually adds.
    With the smooth decay in ``_idle_weight``, warm returns inside the
    protection window charge ≈ the new tool-result tokens (K), while
    longer tool gaps pay a continuously-growing share of the old footprint
    up to a ``(1 − tool_coef) × size`` ceiling.
    """
    if not _admission_enabled() or tree_cache is None or not session_id:
        return False
    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    state = _get_state(state_map, session_id)

    # Stage the new sizing without committing.  ``_compute_required`` below
    # must see the PRE-arrival footprint (``old_size``) so the session's
    # IDLE baseline enters at ``w_idle × old_size``.  If we bumped
    # ``last_total_tokens`` up-front, the IDLE baseline would already
    # include the new arrival, and the ``new_demand`` term below would
    # add the full new_total again — double-counting the warm return.
    old_size = state.last_total_tokens
    new_input = int(input_len) if input_len and input_len > 0 else 0
    new_total = max(old_size, new_input)

    state.inflight_count += 1
    prior = state.status

    if prior == STATUS_PAUSED:
        if new_input > 0:
            state.last_input_len = new_input
            state.last_total_tokens = new_total
        if state.paused_since <= 0.0:
            state.paused_since = _decision_time(tree_cache)
        _maybe_log_summary(tree_cache, state_map, paused)
        return True

    if prior == STATUS_ACTIVE:
        if new_input > 0:
            state.last_input_len = new_input
            state.last_total_tokens = new_total
        state.paused_since = 0.0
        _maybe_log_summary(tree_cache, state_map, paused)
        return False

    # prior == STATUS_IDLE — capacity check uses a *transition-incremental*
    # new_demand, not the full new_total.  The session is already accounted
    # for in ``required_now`` as an IDLE contributor at ``w_idle × old_size``;
    # moving to ACTIVE upgrades that to ``1.0 × new_total``.  Increment:
    #
    #     new_demand = new_total − w_idle × old_size
    #
    # With the smooth exponential decay in ``_idle_weight``, w_idle = 1.0
    # deep inside the protection window and decays continuously toward
    # tool_coef outside it.  Representative cases:
    #   * protection window + unchanged size (w=1.0)        → 0
    #   * protection window + grown by K     (w=1.0)        → K  (tool-result tokens)
    #   * slightly past window + unchanged   (w≈0.7-0.9)    → (1−w) × size
    #   * deep post-window + unchanged       (w→tool_coef)  → (1−tool_coef)×size
    #   * deep post-window + grown by K      (w→tool_coef)  → (1−tool_coef)×old + K
    from kvcached.integration.sglang.session_schedule_stats import (
        get_protection_window,
    )
    t_protect = get_protection_window(tree_cache)
    w_idle = _idle_weight(
        state, _decision_time(tree_cache), t_protect, _tool_coefficient()
    )

    target = _target_active(tree_cache)
    n_active_now = _count_active(state_map)
    capacity = _device_capacity_tokens(tree_cache)
    safety = _active_safety()
    required_now, _w, _a, _i = _compute_required(tree_cache, state_map)
    new_demand = float(new_total) - w_idle * float(old_size)
    if new_demand < 0.0:
        new_demand = 0.0
    safe_cap = capacity * safety if capacity > 0 else float("inf")

    over_ceiling = (n_active_now + 1) > target
    over_capacity = (required_now + new_demand) > safe_cap
    over = over_ceiling or over_capacity

    if not over:
        if new_input > 0:
            state.last_input_len = new_input
            state.last_total_tokens = new_total
        state.status = STATUS_ACTIVE
        state.paused_since = 0.0
        if _admission_debug_enabled():
            logger.debug(
                "admission IDLE→ACTIVE sid=%s size=%d w_idle=%.2f "
                "n_active=%d/%d required=%.0f+%.0f cap=%.0f",
                session_id,
                new_total,
                w_idle,
                n_active_now,
                target,
                required_now,
                new_demand,
                safe_cap,
            )
        _maybe_log_summary(tree_cache, state_map, paused)
        return False

    # Over — try the swap.  Commit sizing first so ``_find_smallest_victim``
    # compares against the true new footprint.
    if new_input > 0:
        state.last_input_len = new_input
        state.last_total_tokens = new_total
    victim_sid = _find_smallest_victim(state_map, session_id, new_total)

    if victim_sid is not None:
        victim = state_map[victim_sid]
        victim_prior = victim.status
        pause_now = _decision_time(tree_cache)
        # Immediate PAUSED transition on the victim.  No deferred mark.
        victim.status = STATUS_PAUSED
        victim.paused_since = pause_now
        paused[victim_sid] = None
        # New arrival admitted.
        state.status = STATUS_ACTIVE
        state.paused_since = 0.0
        if _admission_debug_enabled():
            logger.debug(
                "admission SWAP sid=%s size=%d admitted; victim=%s prior=%s "
                "size=%d inflight=%d → PAUSED (over_ceiling=%s over_cap=%s)",
                session_id,
                new_total,
                victim_sid,
                "ACTIVE" if victim_prior == STATUS_ACTIVE else "IDLE",
                victim.last_total_tokens,
                victim.inflight_count,
                over_ceiling,
                over_capacity,
            )
        _maybe_log_summary(tree_cache, state_map, paused)
        return False

    # No smaller victim exists — pause the new arrival itself.
    state.status = STATUS_PAUSED
    state.paused_since = _decision_time(tree_cache)
    paused[session_id] = None
    if _admission_debug_enabled():
        logger.debug(
            "admission IDLE→PAUSED sid=%s size=%d w_idle=%.2f "
            "n_active=%d/%d required=%.0f+%.0f cap=%.0f (no smaller victim)",
            session_id,
            new_total,
            w_idle,
            n_active_now,
            target,
            required_now,
            new_demand,
            safe_cap,
        )
    _maybe_log_summary(tree_cache, state_map, paused)
    return True


def notify_session_admitted(
    tree_cache: Any, session_id: Optional[str]
) -> None:
    """Commit a session admission after native PrefillAdder accepted it.

    Arrival may have classified a session as ACTIVE or PAUSED, but neither is
    a physical commit.  This callback is invoked only after the request enters
    native ``can_run_list``.  It therefore retires a prior capacity rejection
    and makes the existing session gate agree with the actual allocator
    outcome without incrementing arrival accounting a second time.
    """
    if not _admission_enabled() or tree_cache is None or not session_id:
        return
    sid = str(session_id)
    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
    was_capacity_blocked = isinstance(pressure, dict) and sid in pressure
    if was_capacity_blocked:
        pressure.pop(sid, None)
    state = state_map.get(sid)
    if state is None:
        state_map[sid] = SessionAdmissionState(
            status=STATUS_ACTIVE,
            inflight_count=1,
        )
        paused.pop(sid, None)
    elif was_capacity_blocked:
        state.status = STATUS_ACTIVE
        _clear_paused_since(state, _decision_time(tree_cache))
        paused.pop(sid, None)


def update_admission_on_completion(
    tree_cache: Any,
    session_id: Optional[str],
    input_len: Optional[int] = None,
    output_len: Optional[int] = None,
) -> None:
    """Handle a request completion.

    Decrements ``inflight_count`` by one.  Status transition:

      * if status == ACTIVE and inflight becomes 0 → IDLE (tool-gap)
      * if status == PAUSED → stays PAUSED regardless of inflight value
          (inflight=0 after this decrement = BANNED state: no pending req,
           gate still closed until ``_greedy_resume`` lifts it)
      * otherwise no transition (pipelined completion, some reqs still live)

    When ``input_len`` and ``output_len`` are both provided, updates
    ``state.last_total_tokens`` to ``input + output`` — the session's real
    KV footprint for this completed turn, used for swap-victim sizing.
    """
    if not _admission_enabled() or not session_id:
        return
    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    state = state_map.get(session_id)
    if state is None:
        return

    state.last_completion_time = _decision_time(tree_cache)
    if input_len is not None and output_len is not None:
        total = int(input_len) + int(output_len)
        if total > 0:
            state.last_total_tokens = total
            # At completion the request's just-produced KV is resident.  A
            # later native rejection invalidates this optimistic hint before
            # it can repeatedly reopen an unsafe request.
            state.resident_hint_tokens = total

    if state.inflight_count > 0:
        state.inflight_count -= 1

    if state.inflight_count == 0 and state.status == STATUS_ACTIVE:
        state.status = STATUS_IDLE
        state.paused_since = 0.0
        # Defensive cleanup — ACTIVE sessions shouldn't be in paused dict,
        # but any stale entry would break is_session_paused semantics.
        paused.pop(session_id, None)
        if _admission_debug_enabled():
            logger.debug(
                "admission ACTIVE→IDLE sid=%s (inflight exhausted)",
                session_id,
            )
    if state.inflight_count == 0:
        pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
        if isinstance(pressure, dict):
            pressure.pop(str(session_id), None)
    # If state.status == STATUS_PAUSED: stay PAUSED.  When inflight drops
    # to 0, the session becomes BANNED (PAUSED with inflight=0).  A genuine
    # BANNED session has no work to resume; if SGLang still has a queued
    # request, periodic waiting-queue reconciliation restores the lost live
    # count before invoking _greedy_resume.

    # Try to drain the paused pool.
    _greedy_resume(tree_cache)
    _maybe_log_summary(tree_cache, state_map, paused)


def is_session_paused(tree_cache: Any, session_id: Optional[str]) -> bool:
    if not _admission_enabled() or not session_id:
        return False
    paused = getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None)
    if not paused:
        return False
    return session_id in paused


def clear_admission_session(tree_cache: Any, session_id: Optional[str]) -> None:
    """Called on session_close; remove all controller state for the session."""
    if not session_id:
        return
    state_map = getattr(tree_cache, _ADMISSION_STATE_ATTR, None)
    if state_map is not None:
        state_map.pop(session_id, None)
    paused = getattr(tree_cache, _PAUSED_SESSIONS_ATTR, None)
    if paused is not None:
        paused.pop(session_id, None)
    pressure = getattr(tree_cache, _CAPACITY_PRESSURE_ATTR, None)
    if isinstance(pressure, dict):
        pressure.pop(str(session_id), None)


def periodic_admission_check(tree_cache: Any, waiting_queue: Any = None) -> None:
    """Called from the scheduler tick wrap.  Throttled internally.

    Per tick (throttled):
      1. Refresh the cross-session-dedup savings cache from live radix
         state.  This feeds ``_compute_required`` → the admission gate's
         capacity check will see the most recent storage savings.
      2. ``_greedy_resume`` drains PAUSED sessions into available slack.
      3. Log a periodic summary.
    """
    counter = advance_session_clock(tree_cache)
    if not _admission_enabled():
        return
    tp_symmetric = _tp_symmetric_mode(tree_cache)
    tick_every = _tick_every()
    interval_s = _nonnegative_seconds(_PERIODIC_INTERVAL_S_ENV, 0.0)
    if tp_symmetric:
        # Do not use a local wall-clock throttle in an SPMD scheduler. Turn
        # the configured interval into a shared logical-step cadence. This
        # bounds overhead while making every rank reconcile admission state
        # at the same batch boundary.
        interval_ticks = max(
            tick_every,
            int(math.ceil(interval_s * _logical_ticks_per_second())),
        )
        if counter % interval_ticks != 0:
            return
    elif counter % tick_every != 0:
        return
    # Completions already invoke _greedy_resume immediately.  This periodic
    # path exists for slow changes (idle-weight aging, cross-session sharing,
    # and a GMM budget update), so running a full radix/session reconciliation
    # several times per second only steals the inference scheduler.  A wall-
    # clock bound preserves the state machine and native PrefillAdder commit
    # point while amortizing the exact shared-residency scan.  Zero retains the
    # legacy every-K-ticks behavior for unit tests and explicit ablations.
    if not tp_symmetric:
        now_ns = time.monotonic_ns()
        interval_ns = int(interval_s * 1e9)
        last_ns = int(getattr(tree_cache, _PERIODIC_LAST_NS_ATTR, 0) or 0)
        if interval_ns > 0 and last_ns > 0 and now_ns - last_ns < interval_ns:
            return
        setattr(tree_cache, _PERIODIC_LAST_NS_ATTR, now_ns)
    started_ns = time.monotonic_ns()
    capacity = _device_capacity_tokens(tree_cache)
    capacity_done_ns = time.monotonic_ns()
    if capacity <= 0:
        return
    state_map = _get_state_map(tree_cache)
    paused = _get_paused_set(tree_cache)
    # Reconcile event accounting before computing the admission set.  This is
    # intentionally behind the existing wall-clock throttle, so inspecting a
    # large waiting queue cannot become per-decode-step scheduler overhead.
    reconcile_admission_with_waiting_queue(tree_cache, waiting_queue)
    # Refresh cross-session dedup first so greedy_resume sees an up-to-date
    # ``remaining``.
    _refresh_cross_session_savings(tree_cache, state_map)
    sharing_done_ns = time.monotonic_ns()
    _greedy_resume(tree_cache)
    resume_done_ns = time.monotonic_ns()
    _maybe_log_summary(tree_cache, state_map, paused)
    finished_ns = time.monotonic_ns()
    elapsed_ns = max(0, finished_ns - started_ns)
    phase_ns = {
        "capacity_ns": max(0, capacity_done_ns - started_ns),
        "sharing_ns": max(0, sharing_done_ns - capacity_done_ns),
        "resume_ns": max(0, resume_done_ns - sharing_done_ns),
        "summary_ns": max(0, finished_ns - resume_done_ns),
    }
    stats = getattr(tree_cache, _CONTROL_STATS_ATTR, None)
    if not isinstance(stats, dict):
        stats = {
            "count": 0,
            "slow_count": 0,
            "total_ns": 0,
            "maximum_ns": 0,
            "last_ns": 0,
            "queue_repair_count": 0,
            "maximum_capacity_ns": 0,
            "maximum_sharing_ns": 0,
            "maximum_resume_ns": 0,
            "maximum_summary_ns": 0,
        }
        setattr(tree_cache, _CONTROL_STATS_ATTR, stats)
    stats["queue_repair_count"] = int(
        getattr(tree_cache, _QUEUE_REPAIR_COUNT_ATTR, 0) or 0
    )
    stats["count"] += 1
    stats["total_ns"] += elapsed_ns
    stats["last_ns"] = elapsed_ns
    stats["maximum_ns"] = max(int(stats["maximum_ns"]), elapsed_ns)
    for phase, value in phase_ns.items():
        maximum_key = f"maximum_{phase}"
        stats[maximum_key] = max(int(stats.get(maximum_key, 0)), value)
    warning_ns = int(
        _nonnegative_seconds(_CONTROL_WARNING_S_ENV, 0.05) * 1e9
    )
    if elapsed_ns >= warning_ns:
        stats["slow_count"] += 1
        logger.warning(
            "[admission-control-overhead] elapsed_ms=%.3f count=%d "
            "sessions=%d paused=%d capacity_ms=%.3f sharing_ms=%.3f "
            "resume_ms=%.3f summary_ms=%.3f",
            elapsed_ns / 1e6,
            stats["count"],
            len(state_map),
            len(paused),
            phase_ns["capacity_ns"] / 1e6,
            phase_ns["sharing_ns"] / 1e6,
            phase_ns["resume_ns"] / 1e6,
            phase_ns["summary_ns"] / 1e6,
        )


def record_prefill_cache_hit(
    tree_cache: Any,
    cached_tokens: int,
    new_tokens: int,
    session_id: Optional[str] = None,
) -> None:
    """Refresh the per-session resident hint from an existing CMM event.

    This is not the old cache-hit EMA and is not used to infer cross-session
    storage savings.  It records only the prefix extent already observed at
    the native cache-match/insert point, allowing ``_greedy_resume`` to avoid
    synchronous radix-path walks in the inference scheduler.  The value is an
    advisory ordering hint; native PrefillAdder still decides whether the
    request can physically commit, and a rejection clears the hint.
    """
    if not _admission_enabled() or tree_cache is None or not session_id:
        return
    state = _get_state(_get_state_map(tree_cache), str(session_id))
    observed = max(0, int(cached_tokens or 0)) + max(0, int(new_tokens or 0))
    if observed > 0:
        state.resident_hint_tokens = max(
            int(state.resident_hint_tokens), observed
        )


def notify_session_node_device_evicted(
    tree_cache: Any,
    node: Any,
    num_tokens: Optional[int] = None,
    session_ids: Any = None,
) -> None:
    """Decrement ``resident_hint_tokens`` when a device-resident node leaves GPU.

    Keeps ``resident_hint_tokens`` O(1) event-maintained across both completion
    and eviction events without scanning radix paths inside ``_greedy_resume``.
    """
    if not _admission_enabled() or tree_cache is None or node is None:
        return
    val = getattr(node, "value", None)
    if val is None and num_tokens is None:
        return
    state_map = getattr(tree_cache, _ADMISSION_STATE_ATTR, None)
    if not isinstance(state_map, dict) or not state_map:
        return
    active_sids = (
        session_ids
        if session_ids is not None
        else getattr(node, "session_ids", None)
    )
    if not active_sids:
        return
    evicted = 0
    if num_tokens is not None:
        try:
            evicted = int(num_tokens)
        except (TypeError, ValueError):
            evicted = 0
    if evicted <= 0:
        key = getattr(node, "key", None)
        if key is not None:
            try:
                evicted = int(len(key))
            except TypeError:
                evicted = 0
    if evicted <= 0 and val is not None:
        try:
            evicted = int(len(val))
        except TypeError:
            evicted = 0
    if evicted <= 0:
        return
    for sid in tuple(active_sids):
        st = state_map.get(str(sid))
        if st is not None:
            st.resident_hint_tokens = max(
                0, int(st.resident_hint_tokens) - evicted
            )


def sync_session_resident_hint_from_path(
    tree_cache: Any,
    session_id: Optional[str],
    last_node: Any,
) -> None:
    """Re-anchor ``resident_hint_tokens`` to the live device path at turn end."""
    if (
        not _admission_enabled()
        or tree_cache is None
        or not session_id
        or last_node is None
    ):
        return
    state_map = getattr(tree_cache, _ADMISSION_STATE_ATTR, None)
    if not isinstance(state_map, dict):
        return
    st = state_map.get(str(session_id))
    if st is None:
        return
    root = getattr(tree_cache, "root_node", None)
    cur = last_node
    resident_total = 0
    saw_key = False
    while cur is not None and cur is not root:
        key = getattr(cur, "key", None)
        if key is not None:
            try:
                klen = int(len(key))
                saw_key = True
            except TypeError:
                klen = 0
            if klen > 0 and getattr(cur, "value", None) is not None:
                resident_total += klen
        cur = getattr(cur, "parent", None)
    if saw_key:
        st.resident_hint_tokens = resident_total
