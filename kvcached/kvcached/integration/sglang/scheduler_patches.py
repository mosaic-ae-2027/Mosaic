"""
Scheduler-specific SGLang patches.

These patches aim to make kvcached shrink "success-first" by proactively
retracting requests when shrink is blocked by locked KV pages.
"""

from __future__ import annotations

import hashlib
import json
import os
import time
import types
from collections import defaultdict
from typing import Any, Iterable, Mapping

import torch

from kvcached.integration.patch_base import BasePatch, enable_kvcached
from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_BUDGET_TERMINAL,
    FEATURE_AME_STATE_STAMP,
    FEATURE_AME_SEMANTIC_RETENTION,
    FEATURE_OBSERVABILITY,
    FEATURE_SESSION_EVICTION,
    FEATURE_SESSION_OWNERSHIP,
    FEATURE_SESSION_SCHEDULING,
    FEATURE_SHRINK,
    is_feature_enabled,
)
from kvcached.integration.version_utils import VersionAwarePatch, version_range
from kvcached.utils import get_kvcached_logger

from kvcached.integration.sglang.patches import (
    SGLANG_ALL_RANGE,
    _kvcached_shrink_overhang_tokens,
)
from kvcached.integration.sglang.session_kvcache_helpers import (
    pop_expired_session_ids,
    refresh_scheduler_session_timeout,
    request_session_id,
    release_session_protection,
    retire_session_cache,
    session_debug_enabled,
    sweep_expired_protection,
)
from kvcached.integration.sglang.session_admission_controller import (
    _admission_enabled,
    _decision_time,
    advance_session_clock,
    clear_admission_session,
    defer_admission_for_capacity,
    is_session_paused,
    notify_session_admitted,
    periodic_admission_check,
    update_admission_on_arrival,
)
from kvcached.integration.sglang.session_schedule_stats import (
    clear_session_stats,
    ensure_session_first_request_time,
    get_session_stats,
    update_ema_session_length,
    update_session_stats_on_arrival,
)
from kvcached.integration.sglang.ame_semantic_retention import (
    clear_provisional_semantic_session_protection,
    load_private_semantic_retention_plan,
    mark_materialized_semantic_session,
    preempt_provisional_semantic_session_protection,
    reconcile_private_semantic_retention,
    release_semantic_session_protection,
)

logger = get_kvcached_logger()

_KVCACHED_RETRACTING_ATTR = "_kvcached_retracting"
_TP_PREFILL_BUDGET_ATTR = "_kvcached_tp_prefill_admission_budget"
_PREFILL_ADDER_BUDGET_PATCH_ATTR = "__kvcached_tp_prefill_budget_patch__"
_MISSING_ATTR = object()
_EMPTY_PREFILL_REOPEN_SIGNATURE_ATTR = "_kvcached_empty_prefill_reopen_signature"
_EMPTY_PREFILL_REOPEN_COUNT_ATTR = "_kvcached_empty_prefill_reopen_count"
_EMPTY_PREFILL_REOPEN_LAST_NS_ATTR = "_kvcached_empty_prefill_reopen_last_ns"
_EMPTY_PREFILL_REOPEN_LAST_WARNING_NS_ATTR = (
    "_kvcached_empty_prefill_reopen_last_warning_ns"
)
_AME_STATE_STAMP_LAST_NS_ATTR = "_kvcached_ame_state_stamp_last_ns"
_AME_RETENTION_LAST_NS_ATTR = "_kvcached_ame_retention_last_ns"
_CMM_DEFERRED_CHUNK_DEMAND_ATTR = "_kvcached_cmm_deferred_chunk_demand"
_CMM_DEFERRED_CHUNK_COUNT_ATTR = "_kvcached_cmm_deferred_chunk_count"
_AME_CONTROL_HOOK_STATS_ATTR = "_kvcached_ame_control_hook_stats"
_CHUNKED_REQ_MUTATED_FIELDS = (
    "fill_ids",
    "prefix_indices",
    "last_node",
    "last_host_node",
    "host_hit_length",
    "cache_protected_len",
    "extend_input_len",
    "mamba_branching_seqlen",
)


class _CMMDeferredChunkAdmission(RuntimeError):
    """Abort one native prefill-admission pass without losing its continuation.

    This exception never crosses the CMM boundary.  The scheduler wrapper
    catches it and returns an empty prefill cut, allowing the running decode
    batch to release capacity before the continuation is retried.
    """


def _snapshot_chunked_req(req: Any) -> dict[str, Any]:
    """Snapshot fields replaced by SGLang ``init_next_round_input``."""

    return {
        field: getattr(req, field, _MISSING_ATTR)
        for field in _CHUNKED_REQ_MUTATED_FIELDS
    }


def _restore_chunked_req(req: Any, snapshot: dict[str, Any]) -> None:
    """Roll back a pre-commit chunk refresh after a CMM rejection."""

    for field, value in snapshot.items():
        try:
            if value is _MISSING_ATTR:
                if hasattr(req, field):
                    delattr(req, field)
            else:
                setattr(req, field, value)
        except Exception:
            pass


def _env_seconds(name: str, default: float) -> float:
    try:
        value = float(os.getenv(name, str(default)))
    except (TypeError, ValueError):
        return default
    return value if value >= 0.0 else default


def _safe_point_due(
    scheduler: Any,
    attr: str,
    *,
    default_s: float,
    interval_env: str = "KVCACHED_AME_SAFE_POINT_INTERVAL_S",
) -> bool:
    """Rate-limit passive control-plane work without touching native scheduling."""

    interval_s = _env_seconds(interval_env, default_s)
    now_ns = time.monotonic_ns()
    last_ns = int(getattr(scheduler, attr, 0) or 0)
    if last_ns and now_ns - last_ns < int(interval_s * 1e9):
        return False
    setattr(scheduler, attr, now_ns)
    return True


def _record_control_hook_latency(
    scheduler: Any, hook: str, started_ns: int
) -> None:
    """Record component-opaque scheduler control overhead.

    Only calls above the configured threshold are logged, so the measurement
    cannot itself turn the hot scheduler path into a verbose control loop.
    Aggregate counters are attached to the scheduler and copied into the next
    read-only CMM state stamp for experiment diagnosis; they are not consumed
    by the GMM objective.
    """

    elapsed_ns = max(0, time.monotonic_ns() - int(started_ns))
    stats = getattr(scheduler, _AME_CONTROL_HOOK_STATS_ATTR, None)
    if not isinstance(stats, dict):
        stats = {}
        setattr(scheduler, _AME_CONTROL_HOOK_STATS_ATTR, stats)
    row = stats.get(hook)
    if not isinstance(row, dict):
        row = {
            "count": 0,
            "slow_count": 0,
            "total_ns": 0,
            "maximum_ns": 0,
            "last_ns": 0,
        }
        stats[hook] = row
    row["count"] += 1
    row["total_ns"] += elapsed_ns
    row["last_ns"] = elapsed_ns
    row["maximum_ns"] = max(int(row["maximum_ns"]), elapsed_ns)
    warning_ns = int(
        _env_seconds("KVCACHED_AME_CONTROL_HOOK_WARNING_S", 0.05) * 1e9
    )
    if elapsed_ns >= warning_ns:
        row["slow_count"] += 1
        logger.warning(
            "[ame-control-overhead] hook=%s elapsed_ms=%.3f count=%d",
            hook,
            elapsed_ns / 1e6,
            row["count"],
        )


def _mark_req_retracting(req: Any) -> tuple[bool, Any]:
    had_attr = hasattr(req, _KVCACHED_RETRACTING_ATTR)
    old_value = getattr(req, _KVCACHED_RETRACTING_ATTR, None)
    try:
        setattr(req, _KVCACHED_RETRACTING_ATTR, True)
    except Exception:
        pass
    return had_attr, old_value


def _restore_req_retracting(req: Any, marker_state: tuple[bool, Any]) -> None:
    had_attr, old_value = marker_state
    try:
        if had_attr:
            setattr(req, _KVCACHED_RETRACTING_ATTR, old_value)
        elif hasattr(req, _KVCACHED_RETRACTING_ATTR):
            delattr(req, _KVCACHED_RETRACTING_ATTR)
    except Exception:
        pass


def _ensure_native_retraction_marker(batch: Any) -> bool:
    """Mark SGLang's native decode retraction as non-terminal.

    Upstream ``ScheduleBatch.release_req`` calls
    ``release_kv_cache(..., is_insert=False)`` before requeuing the same
    request.  That callback shares the cache-finished path used by a real
    abort, so the CMM must carry an explicit request-local marker while the
    native release executes.  Our shrink-specific retraction already uses the
    same marker; wrapping the native method makes both paths obey one request
    lifecycle contract.
    """

    batch_type = type(batch)
    marker = "__kvcached_native_retraction_marker__"
    if bool(getattr(batch_type, marker, False)):
        return True
    original_release_req = getattr(batch_type, "release_req", None)
    if not callable(original_release_req):
        return False

    def _wrapped_release_req(self_batch: Any, idx: int, *args: Any, **kwargs: Any):
        reqs = getattr(self_batch, "reqs", None)
        req = None
        try:
            req = reqs[int(idx)] if reqs is not None else None
        except (IndexError, TypeError, ValueError):
            req = None
        marker_state = _mark_req_retracting(req) if req is not None else None
        try:
            return original_release_req(self_batch, idx, *args, **kwargs)
        finally:
            if req is not None and marker_state is not None:
                _restore_req_retracting(req, marker_state)

    setattr(_wrapped_release_req, marker, True)
    setattr(batch_type, "release_req", _wrapped_release_req)
    setattr(batch_type, marker, True)
    return True


def _env_flag(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def _admit_to_target_active(scheduler: Any) -> bool:
    # Gate the shrink admission-to-target relaxation (rationale in
    # KVCacheManager.available_size). TP=1 only: at TP>1 per-rank inuse
    # divergence would desync the batch. Default-on, env-overridable for rollback.
    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    return tp_size <= 1 and _env_flag("KVCACHED_SHRINK_ADMIT_TO_TARGET", True)


def _safe_rank() -> int:
    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return int(torch.distributed.get_rank())
    except Exception:
        pass
    return 0


def _serve_ame_state_stamps_at_safe_point(scheduler: Any) -> None:
    """Serve passive read-only stamps from any scheduler-owned safe point."""

    if not enable_kvcached() or _safe_rank() != 0:
        return
    if not _safe_point_due(
        scheduler, _AME_STATE_STAMP_LAST_NS_ATTR, default_s=0.1
    ):
        return
    started_ns = time.monotonic_ns()
    served = ()
    try:
        from kvcached.integration.sglang.ame_cmm_state_stamp import (
            serve_cmm_state_stamp_requests,
        )

        served = serve_cmm_state_stamp_requests(scheduler)
    except Exception:
        logger.warning("AME CMM state-stamp observation failed", exc_info=True)
    finally:
        # The scheduler checks a lock-free notification word at each bounded
        # safe point.  Do not turn that no-work fast path into instrumentation
        # work or report it as a state materialization.  Only an explicitly
        # requested CMM observation belongs in control-plane latency stats.
        if served:
            _record_control_hook_latency(scheduler, "state_stamp", started_ns)


def _reconcile_ame_retention_at_safe_point(scheduler: Any) -> None:
    """Poll a private plan at a bounded rate; plans are latest-value files."""

    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    if tp_size > 1:
        _reconcile_tp_ame_retention_at_safe_point(scheduler)
        return

    # The launcher sets KVCACHED_AME_SAFE_POINT_INTERVAL_S for live engines.
    # Keep the zero default for direct/unit callers, where two independent
    # safe-point hooks in one synthetic scheduler invocation must both run.
    if not _safe_point_due(
        scheduler,
        _AME_RETENTION_LAST_NS_ATTR,
        default_s=0.0,
        interval_env="KVCACHED_AME_RETENTION_INTERVAL_S",
    ):
        return
    started_ns = time.monotonic_ns()
    try:
        reconcile_private_semantic_retention(scheduler)
    finally:
        _record_control_hook_latency(scheduler, "semantic_retention", started_ns)


def _tp_retention_sync_interval() -> int:
    # The TP path must use a deterministic scheduler-step boundary rather
    # than rank-local wall clocks.  Sixteen steps made an unchanged latest-
    # value plan execute tens of thousands of object collectives during one
    # Search-R1 run, even though the GMM can publish a plan only once per
    # multi-second control cut.  1024 keeps sub-control-period visibility at
    # production scheduler rates while removing the collective from the GPU
    # batch hot path in steady state.  Deployments with unusually slow or
    # fast scheduler steps can override the component-neutral cadence.
    try:
        return max(
            1,
            int(os.getenv("KVCACHED_AME_TP_RETENTION_SYNC_INTERVAL", "1024")),
        )
    except (TypeError, ValueError):
        return 1024


def _reconcile_tp_ame_retention_at_safe_point(scheduler: Any) -> None:
    """Apply one rank-zero plan identically at a fixed TP boundary.

    Wall-clock polling is unsafe for replicated schedulers: one rank can see a
    new plan first, protect a different radix set, and later choose a different
    prefill batch.  Every rank enters this bounded scheduler-step collective in
    the same order; only rank zero touches the plan file.
    """

    counter = int(getattr(scheduler, "_kvcached_tp_retention_counter", 0) or 0) + 1
    scheduler._kvcached_tp_retention_counter = counter
    if counter % _tp_retention_sync_interval() != 0:
        return
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return
    tp_group = getattr(scheduler, "tp_group", None)
    if tp_group is None:
        return
    cpu_group = getattr(tp_group, "cpu_group", tp_group)
    ranks = getattr(tp_group, "ranks", None)
    try:
        src_rank = int(ranks[0]) if ranks else 0
    except (TypeError, ValueError):
        src_rank = 0
    local_rank = _safe_rank()
    payload: list[Any] = [None]
    if local_rank == src_rank:
        try:
            plan = load_private_semantic_retention_plan(scheduler)
            payload[0] = dict(plan) if isinstance(plan, Mapping) else None
        except Exception:
            logger.warning("AME TP retention plan read failed", exc_info=True)
    started_ns = time.monotonic_ns()
    try:
        torch.distributed.broadcast_object_list(
            payload,
            src=src_rank,
            group=cpu_group,
        )
        if isinstance(payload[0], Mapping):
            reconcile_private_semantic_retention(
                scheduler,
                plan_override=payload[0],
                record_history=(local_rank == src_rank),
            )
    except Exception:
        logger.warning("AME TP retention synchronization failed", exc_info=True)
    finally:
        _record_control_hook_latency(scheduler, "semantic_retention", started_ns)


def _stable_digest(values: Iterable[Any]) -> str:
    h = hashlib.blake2b(digest_size=8)
    for value in values:
        h.update(str(value).encode("utf-8", errors="replace"))
        h.update(b"\0")
    return h.hexdigest()


def _safe_int_call(obj: Any, name: str) -> int | None:
    fn = getattr(obj, name, None)
    if not callable(fn):
        return None
    try:
        return int(fn())
    except Exception:
        return None


def _batch_reqs(batch: Any) -> list[Any]:
    if batch is None:
        return []
    try:
        return list(getattr(batch, "reqs", []) or [])
    except Exception:
        return []


def _maybe_reopen_empty_prefill_admission(scheduler: Any) -> bool:
    """Retry native prefill after an empty running batch stays full.

    SGLang sets ``running_batch.batch_is_full`` after ``NO_TOKEN`` and normally
    clears it when a running batch shrinks.  If that batch is already empty,
    the flag can permanently bypass prefill admission.  Reopening does not
    authorize a request: it only lets the configured local policy and native
    PrefillAdder retry their normal decision/commit sequence.
    """

    if not _env_flag("KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN", True):
        return False
    running_batch = getattr(scheduler, "running_batch", None)
    if running_batch is None or _batch_reqs(running_batch):
        return False
    if not bool(getattr(running_batch, "batch_is_full", False)):
        return False
    waiting = list(getattr(scheduler, "waiting_queue", []) or [])
    if not waiting or getattr(scheduler, "chunked_req", None) is not None:
        return False
    tree_cache = getattr(scheduler, "tree_cache", None)
    runnable = [
        req
        for req in waiting
        if not is_session_paused(
            tree_cache, getattr(req, "session_id", None)
        )
    ]
    if not runnable:
        return False
    signature = (
        tuple(_req_rids(runnable[:4])),
        len(waiting),
        len(runnable),
    )
    now_ns = time.monotonic_ns()
    prior_signature = getattr(
        scheduler, _EMPTY_PREFILL_REOPEN_SIGNATURE_ATTR, None
    )
    prior_ns = int(getattr(scheduler, _EMPTY_PREFILL_REOPEN_LAST_NS_ATTR, 0) or 0)
    retry_ns = int(
        _env_seconds("KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_INTERVAL_S", 0.1)
        * 1e9
    )
    if (
        prior_signature == signature
        and prior_ns > 0
        and now_ns - prior_ns < retry_ns
    ):
        return False
    setattr(scheduler, _EMPTY_PREFILL_REOPEN_SIGNATURE_ATTR, signature)
    setattr(scheduler, _EMPTY_PREFILL_REOPEN_LAST_NS_ATTR, now_ns)
    setattr(
        scheduler,
        _EMPTY_PREFILL_REOPEN_COUNT_ATTR,
        int(getattr(scheduler, _EMPTY_PREFILL_REOPEN_COUNT_ATTR, 0) or 0) + 1,
    )
    running_batch.batch_is_full = False
    # A native NO_TOKEN result can immediately set ``batch_is_full`` again.
    # Keep the bounded retry for liveness, but do not synchronously emit one
    # warning per scheduler retry: under pressure this used to write tens of
    # log records per second from the scheduler process.  The cumulative
    # reopen counter remains available in the component state stamp.
    warning_interval_ns = int(
        _env_seconds("KVCACHED_SGLANG_EMPTY_PREFILL_REOPEN_WARNING_INTERVAL_S", 10.0)
        * 1e9
    )
    prior_warning_ns = int(
        getattr(scheduler, _EMPTY_PREFILL_REOPEN_LAST_WARNING_NS_ATTR, 0) or 0
    )
    if prior_warning_ns <= 0 or now_ns - prior_warning_ns >= warning_interval_ns:
        setattr(scheduler, _EMPTY_PREFILL_REOPEN_LAST_WARNING_NS_ATTR, now_ns)
        logger.warning(
            "[empty-prefill-reopen] retried original session admission "
            "waiting=%d runnable=%d",
            len(waiting),
            len(runnable),
        )
    return True


def _req_rids(reqs: Iterable[Any]) -> list[str]:
    rids: list[str] = []
    for i, req in enumerate(reqs):
        rid = getattr(req, "rid", None)
        rids.append(str(rid if rid is not None else i))
    return rids


def _scheduler_live_request_ids(scheduler: Any) -> set[str]:
    """Return requests that still belong to a native scheduler work set.

    SGLang retains completed nodes in ``Session.req_nodes`` so that later
    continuation requests can refer to them.  A missing ``finished_reason``
    on such a retained node is therefore not, by itself, proof that the
    request is still active.  Close-session cleanup may abort only requests
    that are also present in a native waiting/forward/running work set.
    """

    live: set[str] = set()

    def add(req: Any) -> None:
        finished = getattr(req, "finished", None)
        if callable(finished):
            try:
                if finished():
                    return
            except Exception:
                pass
        elif getattr(req, "finished_reason", None) is not None:
            return
        rid = getattr(req, "rid", None)
        if rid is not None:
            live.add(str(rid))

    for req in list(getattr(scheduler, "waiting_queue", []) or []):
        add(req)
    running_batch = getattr(scheduler, "running_batch", None)
    cur_batch = getattr(scheduler, "cur_batch", None)
    for req in _batch_reqs(running_batch):
        add(req)
    if cur_batch is not None and cur_batch is not running_batch:
        for req in _batch_reqs(cur_batch):
            add(req)
    return live


def _req_debug_sample(reqs: list[Any], limit: int = 4) -> list[dict[str, Any]]:
    if not reqs:
        return []
    sampled = reqs[:limit]
    if len(reqs) > limit:
        sampled = sampled + reqs[-limit:]

    out: list[dict[str, Any]] = []
    for req in sampled:
        session_params = getattr(req, "session_params", None)
        session_id = getattr(req, "session_id", None)
        if session_id is None and session_params is not None:
            session_id = getattr(session_params, "id", None)
        finished = None
        finished_fn = getattr(req, "finished", None)
        if callable(finished_fn):
            try:
                finished = bool(finished_fn())
            except Exception:
                finished = None
        out.append(
            {
                "rid": str(getattr(req, "rid", None)),
                "session_id": str(session_id) if session_id is not None else None,
                "kv_allocated_len": getattr(req, "kv_allocated_len", None),
                "kv_committed_len": getattr(req, "kv_committed_len", None),
                "cache_protected_len": getattr(req, "cache_protected_len", None),
                "finished": finished,
            }
        )
    return out


def _batch_debug_state(scheduler: Any, batch: Any, stage: str) -> dict[str, Any]:
    reqs = _batch_reqs(batch)
    rids = _req_rids(reqs)
    running_batch = getattr(scheduler, "running_batch", None)
    running_reqs = _batch_reqs(running_batch)
    running_rids = _req_rids(running_reqs)
    waiting_queue = list(getattr(scheduler, "waiting_queue", []) or [])
    waiting_rids = _req_rids(waiting_queue[:8])

    tree_cache = getattr(scheduler, "tree_cache", None)
    token_allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if token_allocator is None and tree_cache is not None:
        token_allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    kvcached_allocator = (
        getattr(token_allocator, "kvcached_allocator", None)
        if token_allocator is not None
        else None
    )
    page_allocator = (
        getattr(kvcached_allocator, "page_allocator", None)
        if kvcached_allocator is not None
        else None
    )

    forward_mode = getattr(batch, "forward_mode", None) if batch is not None else None
    forward_mode_name = getattr(forward_mode, "name", None)
    if forward_mode_name is None and forward_mode is not None:
        forward_mode_name = str(forward_mode)

    return {
        "stage": stage,
        "rank": _safe_rank(),
        "tp_rank": getattr(scheduler, "tp_rank", None),
        "tp_size": getattr(scheduler, "tp_size", None),
        "pp_rank": getattr(scheduler, "pp_rank", None),
        "forward_ct": getattr(scheduler, "forward_ct", None),
        "batch_none": batch is None,
        "batch_size": len(reqs),
        "forward_mode": forward_mode_name,
        "batch_is_full": getattr(batch, "batch_is_full", None) if batch is not None else None,
        "is_prefill_only": getattr(batch, "is_prefill_only", None) if batch is not None else None,
        "rids": rids,
        "rid_digest": _stable_digest(rids),
        "req_sample": _req_debug_sample(reqs),
        "running_size": len(running_reqs),
        "running_rid_digest": _stable_digest(running_rids),
        "running_rid_head": running_rids[:8],
        "running_rid_tail": running_rids[-8:],
        "waiting_len": len(waiting_queue),
        "waiting_rid_head": waiting_rids,
        "last_batch_size": len(_batch_reqs(getattr(scheduler, "last_batch", None))),
        "max_total_num_tokens": getattr(scheduler, "max_total_num_tokens", None),
        "available_size": _safe_int_call(token_allocator, "available_size"),
        "evictable_size": _safe_int_call(tree_cache, "evictable_size"),
        "protected_size": _safe_int_call(tree_cache, "protected_size"),
        "kvcached_available_size": _safe_int_call(kvcached_allocator, "available_size"),
        "kvcached_in_shrink": getattr(kvcached_allocator, "in_shrink", None),
        "kvcached_target_num_blocks": getattr(kvcached_allocator, "target_num_blocks", None),
        "page_inuse": _safe_int_call(page_allocator, "get_num_inuse_pages"),
        "page_size": getattr(page_allocator, "page_size", None),
        "num_retracted_reqs": getattr(scheduler, "num_retracted_reqs", None),
    }


def _tp_batch_guard(scheduler: Any, batch: Any, stage: str) -> None:
    """Fail fast when TP ranks are about to run different scheduler batches."""
    if not _env_flag("KVCACHED_SGLANG_TP_BATCH_GUARD", True):
        return
    if not enable_kvcached():
        return

    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    if tp_size <= 1:
        return
    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        return

    local_state = _batch_debug_state(scheduler, batch, stage)
    # The guard is diagnostic and must not become scheduler control-plane
    # overhead.  Exchange only fixed-size signatures on the normal path; full
    # request samples are collected only after a signature mismatch.
    local_signature = {
        "stage": local_state["stage"],
        "rank": local_state["rank"],
        "forward_ct": local_state["forward_ct"],
        "batch_none": local_state["batch_none"],
        "batch_size": local_state["batch_size"],
        "forward_mode": local_state["forward_mode"],
        "rid_digest": local_state["rid_digest"],
        "running_size": local_state["running_size"],
        "running_rid_digest": local_state["running_rid_digest"],
        "available_size": local_state["available_size"],
        "evictable_size": local_state["evictable_size"],
        "protected_size": local_state["protected_size"],
        "kvcached_available_size": local_state["kvcached_available_size"],
        "kvcached_in_shrink": local_state["kvcached_in_shrink"],
        "kvcached_target_num_blocks": local_state["kvcached_target_num_blocks"],
        "page_inuse": local_state["page_inuse"],
    }
    try:
        tp_group = getattr(scheduler, "tp_group", None)
        gather_fn = getattr(tp_group, "all_gather_object", None)
        if callable(gather_fn):
            states = gather_fn(local_signature)
        else:
            world_size = torch.distributed.get_world_size()
            states = [None] * world_size
            torch.distributed.all_gather_object(states, local_signature)
    except Exception:
        logger.warning("[tp-batch-guard] failed to gather TP debug state", exc_info=True)
        return

    batch_keys = {
        (
            state.get("batch_none"),
            state.get("batch_size"),
            state.get("forward_mode"),
            state.get("rid_digest"),
        )
        for state in states
        if state is not None
    }
    running_keys = {
        (
            state.get("running_size"),
            state.get("running_rid_digest"),
        )
        for state in states
        if state is not None
    }
    allocator_keys = {
        (
            state.get("available_size"),
            state.get("evictable_size"),
            state.get("protected_size"),
            state.get("kvcached_available_size"),
            state.get("kvcached_in_shrink"),
            state.get("kvcached_target_num_blocks"),
            state.get("page_inuse"),
        )
        for state in states
        if state is not None
    }

    batch_mismatch = len(batch_keys) > 1
    running_mismatch = len(running_keys) > 1
    allocator_mismatch = len(allocator_keys) > 1

    if allocator_mismatch and not batch_mismatch and not running_mismatch:
        last_warn_ct = int(getattr(scheduler, "_kvcached_tp_guard_last_alloc_warn_ct", -1000))
        forward_ct = int(getattr(scheduler, "forward_ct", 0) or 0)
        if forward_ct - last_warn_ct >= 50:
            scheduler._kvcached_tp_guard_last_alloc_warn_ct = forward_ct
            logger.warning(
                "[tp-batch-guard] allocator state differs across TP ranks stage=%s states=%s",
                stage,
                states,
            )

    if not batch_mismatch and not running_mismatch:
        return

    # A mismatch is already fatal in strict mode.  Pay for the detailed state
    # exchange only now so the resulting artifact remains actionable.
    try:
        if callable(gather_fn):
            detailed_states = gather_fn(local_state)
        else:
            world_size = torch.distributed.get_world_size()
            detailed_states = [None] * world_size
            torch.distributed.all_gather_object(detailed_states, local_state)
    except Exception:
        detailed_states = states

    message = (
        "[tp-batch-guard] TP scheduler state mismatch before forward "
        f"stage={stage} batch_mismatch={batch_mismatch} "
        f"running_mismatch={running_mismatch} states={detailed_states}"
    )
    logger.error(message)
    if _env_flag("KVCACHED_SGLANG_TP_BATCH_GUARD_STRICT", True):
        raise RuntimeError(message)


def _cmm_prefill_budget_enabled() -> bool:
    """Whether the original native commit sees the dynamic CMM budget.

    This is a budget adapter, not a parallel admission gate: it bounds
    PrefillAdder's existing cumulative ``rem_*`` properties and lets native
    ``AddReqResult`` plus the session admission controller retain commit
    authority.  The old environment name remains a compatibility alias.
    """

    configured = os.getenv("KVCACHED_SGLANG_CMM_PREFILL_BUDGET")
    if configured is not None:
        return configured.lower() in ("true", "1", "yes", "on")
    return _admission_enabled() and _env_flag(
        "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET", False
    )


def _patch_prefill_adder_budget_properties(PrefillAdder: Any) -> None:
    if PrefillAdder is None:
        return
    if getattr(PrefillAdder, _PREFILL_ADDER_BUDGET_PATCH_ATTR, False):
        return

    rem_total_prop = getattr(PrefillAdder, "rem_total_tokens", None)
    cur_rem_prop = getattr(PrefillAdder, "cur_rem_tokens", None)
    original_rem_total = getattr(rem_total_prop, "fget", None)
    original_cur_rem = getattr(cur_rem_prop, "fget", None)
    original_add_chunked_req = getattr(PrefillAdder, "add_chunked_req", None)
    if (
        not callable(original_rem_total)
        or not callable(original_cur_rem)
        or not callable(original_add_chunked_req)
    ):
        return

    def _budget_override(adder: Any) -> int | None:
        if getattr(adder, "is_hybrid_swa", False) or getattr(adder, "is_hybrid_ssm_cache", False):
            return None
        allocator = getattr(adder, "token_to_kv_pool_allocator", None)
        value = getattr(allocator, _TP_PREFILL_BUDGET_ATTR, None)
        if value is None:
            return None
        try:
            return int(value)
        except Exception:
            return None

    def _shrink_overhang_for_adder(adder: Any) -> int:
        if getattr(adder, "is_hybrid_swa", False) or getattr(adder, "is_hybrid_ssm_cache", False):
            return 0
        if not enable_kvcached():
            return 0
        return _kvcached_shrink_overhang_tokens(
            getattr(adder, "token_to_kv_pool_allocator", None)
        )

    def _wrapped_rem_total_tokens(adder: Any):
        overhang = _shrink_overhang_for_adder(adder)
        native_rem = original_rem_total(adder) - overhang
        budget = _budget_override(adder)
        if budget is None:
            return native_rem
        # The native property is deliberately dynamic: locking a matched
        # prefix can reduce tree_cache.evictable_size() between two requests
        # in the same admission pass.  The synchronized/CMM budget is only an
        # upper bound; replacing the native value with a frozen snapshot would
        # hide that capacity loss and can admit an oversized final batch.
        return min(
            native_rem,
            budget - getattr(adder, "rem_total_token_offset", 0),
        )

    def _wrapped_cur_rem_tokens(adder: Any):
        overhang = _shrink_overhang_for_adder(adder)
        native_rem = original_cur_rem(adder) - overhang
        budget = _budget_override(adder)
        if budget is None:
            return native_rem
        return min(
            native_rem,
            budget - getattr(adder, "cur_rem_token_offset", 0),
        )

    def _wrapped_add_chunked_req(adder: Any, req: Any):
        """Stop an unsafe admission pass without losing its continuation.

        Upstream deliberately forces an existing chunked request into the
        next batch when ``rem_total_tokens <= 0``.  That avoids dropping the
        logical continuation, but it bypasses the CMM capacity proof and can
        make ``prepare_for_extend`` process-fatal under an elastic budget.  A
        plain ``return req`` is not safe either: native scheduling then admits
        unrelated waiting requests even though the continuation was omitted
        from ``can_run_list``, violating SGLang's chunk/batch invariant.

        If physical CMM capacity can serve the immediate chunk, preserve the
        native forced-continuation behavior.  Otherwise raise a private signal
        that the outer CMM wrapper converts into an empty prefill cut.  Decode
        completion or a later opaque GMM budget increase can then make
        progress safely.
        """

        overhang = _shrink_overhang_for_adder(adder)
        budget = _budget_override(adder)
        if budget is not None or overhang > 0:
            try:
                remaining = min(
                    int(getattr(adder, "rem_chunk_tokens")),
                    int(adder.rem_total_tokens),
                )
            except (AttributeError, TypeError, ValueError):
                remaining = None
            if remaining is not None and remaining <= 0:
                immediate_demand = 0
                try:
                    immediate_demand = min(
                        max(0, int(getattr(req, "extend_input_len", 0) or 0)),
                        max(0, int(getattr(adder, "rem_chunk_tokens", 0) or 0)),
                    )
                    page_size = max(1, int(getattr(adder, "page_size", 1) or 1))
                    rounded_demand = (
                        (immediate_demand + page_size - 1) // page_size
                    ) * page_size
                    # Native PrefillAdder rejects equality.  Preserve that
                    # strict commit condition on the exceptional forced-
                    # continuation path; accepting the last available page
                    # can create an extend batch above the realized pool.
                    required_capacity = rounded_demand + page_size
                    available = _safe_int_call(
                        adder.token_to_kv_pool_allocator, "available_size"
                    )
                    evictable = _safe_int_call(
                        getattr(adder, "tree_cache", None), "evictable_size"
                    )
                    physical_capacity = (
                        max(0, max(0, int(available)) + max(0, int(evictable)) - overhang)
                        if available is not None and evictable is not None
                        else None
                    )
                    if (
                        rounded_demand > 0
                        and physical_capacity is not None
                        and required_capacity <= physical_capacity
                    ):
                        if hasattr(
                            adder.token_to_kv_pool_allocator,
                            _CMM_DEFERRED_CHUNK_DEMAND_ATTR,
                        ):
                            delattr(
                                adder.token_to_kv_pool_allocator,
                                _CMM_DEFERRED_CHUNK_DEMAND_ATTR,
                            )
                        result = original_add_chunked_req(adder, req)
                        # The aggregate native remainder was already
                        # non-positive.  Commit this existing continuation by
                        # itself: combining unrelated waiting requests into
                        # the same extend batch defeated the forced-path
                        # safety check and produced >1.0 token usage.
                        setattr(adder, "rem_input_tokens", 0)
                        notify_session_admitted(
                            getattr(adder, "tree_cache", None),
                            getattr(req, "session_id", None),
                        )
                        return result
                    setattr(
                        adder.token_to_kv_pool_allocator,
                        _CMM_DEFERRED_CHUNK_DEMAND_ATTR,
                        required_capacity,
                    )
                    defer_admission_for_capacity(
                        getattr(adder, "tree_cache", None),
                        getattr(req, "session_id", None),
                        required_capacity,
                    )
                    deferred_count = int(
                        getattr(
                            adder.token_to_kv_pool_allocator,
                            _CMM_DEFERRED_CHUNK_COUNT_ATTR,
                            0,
                        )
                        or 0
                    ) + 1
                    setattr(
                        adder.token_to_kv_pool_allocator,
                        _CMM_DEFERRED_CHUNK_COUNT_ATTR,
                        deferred_count,
                    )
                    # Keep live proof without recreating the scheduler-log
                    # bottleneck: report the first event and powers of two.
                    if _safe_rank() == 0 and (
                        deferred_count == 1
                        or deferred_count & (deferred_count - 1) == 0
                    ):
                        logger.warning(
                            "[session-admission-capacity] deferred unsafe existing "
                            "continuation count=%d",
                            deferred_count,
                        )
                except (AttributeError, TypeError, ValueError):
                    pass
                raise _CMMDeferredChunkAdmission()
        allocator = getattr(adder, "token_to_kv_pool_allocator", None)
        if allocator is not None and hasattr(
            allocator, _CMM_DEFERRED_CHUNK_DEMAND_ATTR
        ):
            delattr(allocator, _CMM_DEFERRED_CHUNK_DEMAND_ATTR)
        result = original_add_chunked_req(adder, req)
        notify_session_admitted(
            getattr(adder, "tree_cache", None),
            getattr(req, "session_id", None),
        )
        return result

    setattr(PrefillAdder, "rem_total_tokens", property(_wrapped_rem_total_tokens))
    setattr(PrefillAdder, "cur_rem_tokens", property(_wrapped_cur_rem_tokens))
    setattr(PrefillAdder, "add_chunked_req", _wrapped_add_chunked_req)
    setattr(PrefillAdder, _PREFILL_ADDER_BUDGET_PATCH_ATTR, True)


def _get_tree_cache_and_token_allocator(scheduler: Any) -> tuple[Any, Any]:
    tree_cache = getattr(scheduler, "tree_cache", None)
    allocator = getattr(scheduler, "token_to_kv_pool_allocator", None)
    if allocator is None and tree_cache is not None:
        allocator = getattr(tree_cache, "token_to_kv_pool_allocator", None)
    return tree_cache, allocator


def _scheduler_may_enter_prefill_admission(scheduler: Any) -> bool:
    try:
        waiting_queue = getattr(scheduler, "waiting_queue", []) or []
        chunked_req = getattr(scheduler, "chunked_req", None)
        has_waiting_grammar = False
        grammar_manager = getattr(scheduler, "grammar_manager", None)
        has_waiting_grammars = getattr(grammar_manager, "has_waiting_grammars", None)
        if callable(has_waiting_grammars):
            try:
                has_waiting_grammar = bool(has_waiting_grammars())
            except Exception:
                has_waiting_grammar = False

        if not waiting_queue and chunked_req is None and not has_waiting_grammar:
            return False

        running_batch = getattr(scheduler, "running_batch", None)
        batch_is_full = bool(getattr(running_batch, "batch_is_full", False))
        if (
            batch_is_full
            and chunked_req is None
            and not bool(getattr(scheduler, "try_preemption", False))
            and not has_waiting_grammar
        ):
            return False

        return True
    except Exception:
        return True


def _install_tp_prefill_budget_override(scheduler: Any) -> tuple[Any, Any] | None:
    cmm_budget_enabled = _cmm_prefill_budget_enabled()
    if not cmm_budget_enabled:
        return None
    if not enable_kvcached():
        return None

    if not _scheduler_may_enter_prefill_admission(scheduler):
        return None

    tree_cache, allocator = _get_tree_cache_and_token_allocator(scheduler)
    if tree_cache is None or allocator is None:
        return None
    if getattr(allocator, "kvcached_allocator", None) is None:
        return None

    supports_mamba = getattr(tree_cache, "supports_mamba", None)
    try:
        if callable(supports_mamba) and supports_mamba():
            return None
    except Exception:
        return None
    if callable(getattr(allocator, "full_available_size", None)) and callable(
        getattr(allocator, "swa_available_size", None)
    ):
        return None

    available = _safe_int_call(allocator, "available_size")
    evictable = _safe_int_call(tree_cache, "evictable_size")
    if available is None or evictable is None:
        return None

    # A negative native evictable counter is an accounting fault, never
    # negative physical capacity.  Clamp the two resources independently so
    # stale protection metadata cannot cancel genuinely free blocks and stop
    # every prefill on an otherwise provisioned component, then deduct any
    # active in_shrink overhang above target_num_blocks.
    overhang = _kvcached_shrink_overhang_tokens(allocator)
    local_budget = max(0, max(0, int(available)) + max(0, int(evictable)) - overhang)

    # Admission is a variable-frequency scheduler path.  A collective here
    # can be called by one TP rank while a peer has already entered a model
    # collective, permanently deadlocking both operations.  KVCached budgets
    # are applied symmetrically to every rank, and SGLang mirrors scheduler
    # request state across TP ranks, so each rank derives the same logical cap
    # locally.  Optional TP batch diagnostics run only at the fixed
    # get_next_batch_to_run boundary; this hot path must never communicate.
    admission_budget = max(0, int(local_budget))

    previous = getattr(allocator, _TP_PREFILL_BUDGET_ATTR, _MISSING_ATTR)
    try:
        setattr(allocator, _TP_PREFILL_BUDGET_ATTR, admission_budget)
    except Exception:
        return None
    return allocator, previous


def _restore_tp_prefill_budget_override(marker: tuple[Any, Any] | None) -> None:
    if marker is None:
        return
    allocator, previous = marker
    try:
        if previous is _MISSING_ATTR:
            if hasattr(allocator, _TP_PREFILL_BUDGET_ATTR):
                delattr(allocator, _TP_PREFILL_BUDGET_ATTR)
        else:
            setattr(allocator, _TP_PREFILL_BUDGET_ATTR, previous)
    except Exception:
        pass


def _tp_resize_sync_interval() -> int:
    try:
        return max(1, int(os.getenv("KVCACHED_SGLANG_TP_RESIZE_SYNC_INTERVAL", "1")))
    except Exception:
        return 1


def _tp_physical_capacity_sync_interval() -> int:
    """Cadence for refreshing the rank-symmetric realizable KV ceiling."""

    try:
        return max(
            1,
            int(
                os.getenv(
                    "KVCACHED_SGLANG_TP_PHYSICAL_CAPACITY_SYNC_INTERVAL",
                    "16",
                )
            ),
        )
    except (TypeError, ValueError):
        return 16


def _tp_physical_capacity_scheduler_idle(scheduler: Any) -> bool:
    """Use only replicated SGLang work state to skip an idle TP collective.

    This runs after SGLang broadcasts and processes incoming requests on all
    ranks.  Do not use rank-local clocks, physical memory, or semantic scores
    to decide whether to enter a collective.  Unknown scheduler layouts keep
    the conservative polling behavior.
    """

    required = (
        "waiting_queue", "running_batch", "last_batch", "chunked_req",
        "grammar_manager",
    )
    if any(not hasattr(scheduler, name) for name in required):
        return False
    mode = getattr(scheduler, "disaggregation_mode", None)
    if getattr(mode, "value", mode) not in (None, "null"):
        return False
    if getattr(scheduler, "dllm_config", None) is not None:
        return False
    if int(getattr(scheduler, "pp_size", 1) or 1) != 1:
        return False
    grammar_queue = getattr(scheduler.grammar_manager, "grammar_queue", None)
    if grammar_queue is None or grammar_queue:
        return False
    if scheduler.waiting_queue or scheduler.chunked_req is not None:
        return False
    for name in ("running_batch", "last_batch"):
        batch = getattr(scheduler, name)
        if batch is not None and (
            not hasattr(batch, "reqs") or bool(batch.reqs)
        ):
            return False
    return True


def _maybe_sync_tp_physical_capacity(
    scheduler: Any,
    token_allocator: Any,
    kvcached_allocator: Any,
) -> bool:
    """Publish a TP-symmetric ceiling for physically realizable KV blocks.

    Component budgets cover persistent residency, whereas a long prefill can
    consume additional transient device memory.  KVCached's physical guard
    already observes that pressure per device.  At this fixed replicated-
    scheduler boundary we lower those observations to their minimum, so
    native PrefillAdder never admits a cut that allocator commit cannot
    realize on every TP rank.

    The value is stored as an absolute allocation ceiling (logical in-use +
    physical headroom).  Ordinary alloc/free accounting therefore consumes
    and restores the cached headroom without a collective in the allocation
    hot path.
    """

    if token_allocator is None or kvcached_allocator is None:
        return False
    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    if tp_size <= 1 or not _cmm_prefill_budget_enabled():
        return False

    # Idle engines cannot admit or allocate KV blocks.  Polling CUDA from
    # their tight scheduler loops can stall another co-located engine's
    # decode.  The first boundary with work always refreshes before admission,
    # regardless of the periodic counter, and preserves the all-rank minimum.
    if _tp_physical_capacity_scheduler_idle(scheduler):
        scheduler._kvcached_tp_physical_capacity_was_idle = True
        return False
    was_idle = bool(
        getattr(scheduler, "_kvcached_tp_physical_capacity_was_idle", False)
    )
    scheduler._kvcached_tp_physical_capacity_was_idle = False
    counter = int(
        getattr(scheduler, "_kvcached_tp_physical_capacity_counter", 0) or 0
    ) + 1
    scheduler._kvcached_tp_physical_capacity_counter = counter
    interval = _tp_physical_capacity_sync_interval()
    if counter != 1 and not was_idle and counter % interval != 0:
        return False

    if not (
        torch.distributed.is_available()
        and torch.distributed.is_initialized()
    ):
        return False
    tp_group = getattr(scheduler, "tp_group", None)
    cpu_group = getattr(tp_group, "cpu_group", None)
    if cpu_group is None:
        return False

    # Call the component allocator directly.  The public SGLang allocator
    # exposes the previously synchronized ceiling in TP mode, so reading it
    # here would make the observation self-referential.
    available_fn = getattr(kvcached_allocator, "available_size", None)
    if not callable(available_fn):
        return False
    try:
        local_available = max(0, int(available_fn()))
        local_inuse = max(
            0,
            int(
                getattr(
                    token_allocator,
                    "_kvcached_logical_inuse_blocks",
                    0,
                )
                or 0
            ),
        )
    except (TypeError, ValueError):
        return False

    capacity = torch.tensor(
        [local_inuse + local_available], dtype=torch.int64, device="cpu"
    )
    try:
        torch.distributed.all_reduce(
            capacity,
            op=torch.distributed.ReduceOp.MIN,
            group=cpu_group,
        )
    except Exception:
        logger.warning(
            "[tp-physical-capacity] failed to synchronize realizable capacity",
            exc_info=True,
        )
        return False

    ceiling = max(0, int(capacity.item()))
    token_allocator._kvcached_tp_physical_ceiling_blocks = ceiling
    kvcached_allocator._kvcached_tp_physical_ceiling_blocks = ceiling
    return True


def _tp_resize_prefill_boundary(scheduler: Any) -> bool:
    """Poll after an active prefill without waiting for many long forwards.

    The mode and work sets come from SGLang's replicated scheduler state.
    Never branch a TP collective on a rank-local clock, command-file read,
    allocator value, or GPU memory observation.
    """
    if not _env_flag("KVCACHED_SGLANG_TP_RESIZE_PREFILL_SYNC", True):
        return False
    if int(getattr(scheduler, "pp_size", 1) or 1) != 1:
        return False
    last_batch = getattr(scheduler, "last_batch", None)
    mode = getattr(getattr(last_batch, "forward_mode", None), "name", None)
    if mode not in {"EXTEND", "MIXED"}:
        return False
    # A stale last prefill must not turn an empty scheduler into a tight
    # broadcast loop. Waiting, chunked and running work is TP-replicated.
    return bool(
        getattr(scheduler, "waiting_queue", None)
        or getattr(scheduler, "chunked_req", None) is not None
        or getattr(getattr(scheduler, "running_batch", None), "reqs", None)
    )


def _maybe_apply_tp_resize_target(scheduler: Any, kvcached_allocator: Any) -> bool:
    """Apply external resize target with one TP rank reading shm and broadcasting.

    The shrink path contains TP collectives, so all ranks must make the same
    branch decision before any rank enters resize/shrink.
    """
    if kvcached_allocator is None:
        return False

    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    try:
        # Apply external resize/shrink targets strictly at the scheduler
        # boundary (before PrefillAdder and evict_from_tree_cache), never
        # mid-step inside KVCacheManager._alloc() after eviction already ran.
        kvcached_allocator._kvcached_disable_local_resize_check = True
        kvcached_allocator._kvcached_runtime_tp_size = tp_size
    except Exception:
        pass
    if tp_size <= 1:
        apply_fn = getattr(kvcached_allocator, "maybe_apply_resize_target", None)
        return bool(apply_fn()) if callable(apply_fn) else False

    if not (torch.distributed.is_available() and torch.distributed.is_initialized()):
        if not getattr(scheduler, "_kvcached_tp_resize_sync_no_dist_warned", False):
            scheduler._kvcached_tp_resize_sync_no_dist_warned = True
            logger.warning(
                "[tp-resize-sync] skip external resize target: distributed is not initialized for TP=%s",
                tp_size,
            )
        return False

    counter = int(getattr(scheduler, "_kvcached_tp_resize_sync_counter", 0) or 0) + 1
    scheduler._kvcached_tp_resize_sync_counter = counter
    interval = _tp_resize_sync_interval()
    in_shrink = bool(getattr(kvcached_allocator, "in_shrink", False))
    if (interval > 1 and (counter % interval) != 0 and not in_shrink
            and not _tp_resize_prefill_boundary(scheduler)):
        return False

    tp_group = getattr(scheduler, "tp_group", None)
    if tp_group is None:
        if not getattr(scheduler, "_kvcached_tp_resize_sync_no_group_warned", False):
            scheduler._kvcached_tp_resize_sync_no_group_warned = True
            logger.warning(
                "[tp-resize-sync] skip external resize target: missing tp_group for TP=%s",
                tp_size,
            )
        return False

    cpu_group = getattr(tp_group, "cpu_group", tp_group)
    ranks = getattr(tp_group, "ranks", None)
    try:
        src_rank = int(ranks[0]) if ranks else 0
    except Exception:
        src_rank = 0

    local_rank = _safe_rank()
    target = -1
    if local_rank == src_rank:
        read_fn = getattr(kvcached_allocator, "read_resize_target", None)
        if callable(read_fn):
            try:
                target = int(read_fn())
            except Exception:
                logger.warning("[tp-resize-sync] rank0 failed to read resize target", exc_info=True)
                target = -1

    tensor = torch.tensor([target], dtype=torch.int64, device="cpu")
    try:
        torch.distributed.broadcast(tensor, src=src_rank, group=cpu_group)
    except Exception:
        logger.warning("[tp-resize-sync] failed to broadcast resize target", exc_info=True)
        return False

    target = int(tensor.item())
    if target <= 0:
        return False

    current = int(getattr(kvcached_allocator, "mem_size", 0) or 0)
    if target == current:
        return False

    if _env_flag("KVCACHED_SGLANG_TP_RESIZE_SYNC_DEBUG", False) and local_rank == src_rank:
        logger.info(
            "[tp-resize-sync] applying broadcast resize target current=%s target=%s",
            current,
            target,
        )

    resize_fn = getattr(kvcached_allocator, "resize", None)
    if not callable(resize_fn):
        return False
    return bool(resize_fn(target))


def _get_allocated_by_page(kvcached_allocator: Any) -> dict[int, int]:
    allocated_by_page: dict[int, int] = {}
    for page in list(getattr(kvcached_allocator, "full_pages", {}).values()) + list(
        getattr(kvcached_allocator, "avail_pages", {}).values()
    ):
        num_kv_blocks = getattr(page, "num_kv_blocks", None)
        if num_kv_blocks is None:
            continue
        allocated = int(num_kv_blocks) - int(page.num_free_blocks())
        if allocated > 0:
            allocated_by_page[int(page.page_id)] = int(allocated)
    return allocated_by_page


def _iter_caches_for_allocator(kvcached_allocator: Any) -> Iterable[Any]:
    # Radix caches are registered via RadixCacheShrinkEvictionPatch.
    caches = getattr(kvcached_allocator, "_kvcached_radix_caches", None)
    if not caches:
        return []
    try:
        return list(caches)
    except Exception:
        return []


def _best_effort_evict_unlocked_pages(kvcached_allocator: Any, target_num_pages: int) -> None:
    for cache in _iter_caches_for_allocator(kvcached_allocator):
        evict_fn = getattr(cache, "_kvcached_evict_pages_for_shrink", None)
        if not callable(evict_fn):
            continue
        try:
            evict_fn(int(target_num_pages))
        except Exception:
            # Best-effort.
            continue


def _retract_all_running_for_shrink(scheduler: Any, batch: Any) -> int:
    reqs = list(getattr(batch, "reqs", []) or [])
    if not reqs:
        return 0

    retracted_reqs: list[Any] = []
    retracted_indices: set[int] = set()
    total = len(reqs)
    for idx, req in enumerate(reqs):
        marker_state = _mark_req_retracting(req)
        try:
            batch.release_req(idx, max(total - idx - 1, 0), scheduler.server_args)
            retracted_reqs.append(req)
            retracted_indices.add(idx)
        except Exception:
            logger.warning(
                "[shrink-reset] failed to retract running req during hard reset",
                exc_info=True,
            )
            break
        finally:
            _restore_req_retracting(req, marker_state)

    try:
        keep_indices = [idx for idx in range(total) if idx not in retracted_indices]
        batch.filter_batch(keep_indices=keep_indices)
        batch.batch_is_full = False
    except Exception:
        logger.warning(
            "[shrink-reset] failed to filter running batch after retract-all",
            exc_info=True,
        )
        return 0

    for req in retracted_reqs:
        try:
            scheduler._add_request_to_queue(req, is_retracted=True)
        except Exception:
            logger.warning(
                "[shrink-reset] failed to requeue retracted req during hard reset",
                exc_info=True,
            )

    try:
        prev_retracted = int(getattr(scheduler, "num_retracted_reqs", 0) or 0)
        scheduler.num_retracted_reqs = prev_retracted + len(retracted_reqs)
    except Exception:
        pass

    if len(retracted_reqs) != total:
        return 0

    return len(retracted_reqs)


def _finish_shrink_if_target_reached(
    kvcached_allocator: Any,
    target_mem_size: int,
    target_num_pages: int,
) -> bool:
    """Commit a shrink once the physical target is already satisfied.

    Retraction and radix eviction may release the last obstructing page before
    the fallback reaches allocator/cache reset.  Treating that successful
    release as a reset failure used to leave the scheduler in ``in_shrink``
    and could trigger a needless destructive clear.  Re-measure the public
    physical invariant first and finish through the ordinary resize path.
    """

    page_allocator = getattr(kvcached_allocator, "page_allocator", None)
    resize_fn = getattr(kvcached_allocator, "resize", None)
    if page_allocator is None or not callable(resize_fn):
        return False
    try:
        if int(page_allocator.get_num_inuse_pages()) > int(target_num_pages):
            return False
        resize_fn(int(target_mem_size))
        if int(page_allocator.get_num_inuse_pages()) > int(target_num_pages):
            return False
    except Exception:
        return False
    kvcached_allocator.in_shrink = False
    kvcached_allocator.target_num_blocks = None
    kvcached_allocator._shrink_stale_count = 0
    return True


def _best_effort_hard_reset_for_shrink(
    scheduler: Any,
    kvcached_allocator: Any,
    target_mem_size: int,
    target_num_pages: int,
    *,
    retract_running: bool = False,
) -> bool:
    """Last-resort shrink recovery when eviction/retract make no progress.

    By default this is gated to an empty running batch.  With
    ``retract_running=True``, it first retracts all running requests back to the
    scheduler queue, then rebuilds the cache as the final liveness fallback.
    """
    running_batch = getattr(scheduler, "running_batch", None)
    if running_batch is not None and not running_batch.is_empty():
        if not retract_running:
            return False
        retracted = _retract_all_running_for_shrink(scheduler, running_batch)
        if retracted <= 0 or not running_batch.is_empty():
            return False
    else:
        retracted = 0

    page_allocator = getattr(kvcached_allocator, "page_allocator", None)
    if page_allocator is None:
        return False

    # Returning running work to the local scheduler often releases enough
    # locked state to satisfy the target by itself.  This is a completed
    # progress-preserving shrink, not a reason to clear the radix cache.
    if _finish_shrink_if_target_reached(
        kvcached_allocator, target_mem_size, target_num_pages
    ):
        if _safe_rank() == 0:
            logger.warning(
                "[shrink-reset] target reached after local work return "
                "target=%d retracted=%d; cache reset skipped",
                int(target_num_pages),
                retracted,
            )
        return True

    before_inuse = int(page_allocator.get_num_inuse_pages())
    caches = _iter_caches_for_allocator(kvcached_allocator)

    try:
        for cache in caches:
            # Drop side metadata that points into the old radix tree.  The next
            # prefix match will rebuild these paths from the fresh root.
            for attr in (
                "session_to_nodes",
                "_kvcached_session_protection_set",
                "_kvcached_shrink_node_info_cache",
            ):
                obj = getattr(cache, attr, None)
                if obj is None:
                    continue
                try:
                    obj.clear()
                except Exception:
                    try:
                        delattr(cache, attr)
                    except Exception:
                        pass

            reset_fn = getattr(cache, "reset", None)
            if callable(reset_fn):
                reset_fn()

        # Cache reset may itself discharge the remaining physical debt.  Do
        # not call allocator.clear() in that case: elastic allocators reserve
        # their null block relative to the resized range and a redundant clear
        # can invalidate that reservation.
        if _finish_shrink_if_target_reached(
            kvcached_allocator, target_mem_size, target_num_pages
        ):
            if _safe_rank() == 0:
                logger.warning(
                    "[shrink-reset] target reached after cache reset "
                    "before_inuse=%d target=%d caches=%d retracted=%d",
                    before_inuse,
                    int(target_num_pages),
                    len(caches),
                    retracted,
                )
            return True

        clear_fn = getattr(kvcached_allocator, "clear", None)
        if not callable(clear_fn):
            return False
        clear_fn()

        # After allocator.clear(), only the null block should be reserved.  Now
        # retry the requested shrink against the empty prefix cache.
        resize_fn = getattr(kvcached_allocator, "resize", None)
        if callable(resize_fn):
            resize_fn(int(target_mem_size))

        after_inuse = int(page_allocator.get_num_inuse_pages())
        success = after_inuse <= int(target_num_pages)
        if _safe_rank() == 0:
            logger.warning(
                "[shrink-reset] hard reset after stuck shrink "
                "before_inuse=%d after_inuse=%d target=%d caches=%d "
                "retracted=%d success=%s",
                before_inuse,
                after_inuse,
                int(target_num_pages),
                len(caches),
                retracted,
                success,
            )
        if success:
            kvcached_allocator.in_shrink = False
            kvcached_allocator.target_num_blocks = None
            kvcached_allocator._shrink_stale_count = 0
        return bool(success)
    except Exception:
        # A cleanup primitive can fail after it has already released the
        # obstructing state.  Always certify the physical postcondition before
        # reporting failure and forcing another recovery pass.
        if _finish_shrink_if_target_reached(
            kvcached_allocator, target_mem_size, target_num_pages
        ):
            if _safe_rank() == 0:
                logger.warning(
                    "[shrink-reset] cleanup raised after target convergence; "
                    "accepting completed shrink",
                    exc_info=True,
                )
            return True
        if _safe_rank() == 0:
            logger.warning("[shrink-reset] hard reset failed", exc_info=True)
        return False


def _choose_retract_indices_for_pages(
    batch: Any,
    kvcached_allocator: Any,
    target_num_pages: int,
) -> list[int]:
    """Choose request indices to retract to free whole pages first.

    This selection is page-aware (kvcached physical pages), and is designed for
    shrink success:
      - Prefer pages that become empty after retracting a small set of requests.
      - Tie-break by lower recompute cost (smaller kv_committed_len).
    """
    page_allocator = kvcached_allocator.page_allocator
    block_mem_size = int(kvcached_allocator.block_mem_size)
    page_size = int(page_allocator.page_size)

    inuse_pages = int(page_allocator.get_num_inuse_pages())
    if inuse_pages <= int(target_num_pages):
        return []

    pages_needed = inuse_pages - int(target_num_pages)
    allocated_by_page = _get_allocated_by_page(kvcached_allocator)
    if not allocated_by_page:
        return []

    excluded_pages: set[int] = set()
    null_block = getattr(kvcached_allocator, "null_block", None)
    if null_block:
        try:
            excluded_pages.add(int(page_allocator.get_page_id(int(null_block[0]), block_mem_size)))
        except Exception:
            pass

    reqs = list(getattr(batch, "reqs", []) or [])
    if len(reqs) <= 1:
        return []

    # page -> set(req_idx) to retract so that this page can be fully released:
    #   - retract frees per-request KV blocks beyond cache_protected_len
    #   - retract also unlocks radix nodes along the request path, allowing
    #     page-aware eviction to delete those nodes and free their blocks
    required_reqs_by_page: dict[int, set[int]] = defaultdict(set)

    # Directly freeable blocks on each page (freed by retract itself).
    freeable_blocks_by_page: dict[int, int] = defaultdict(int)

    req_cost: dict[int, int] = {}
    req_rid: dict[int, str] = {}

    req_to_token = batch.req_to_token_pool.req_to_token
    for i, req in enumerate(reqs):
        req_rid[i] = str(getattr(req, "rid", i))
        req_cost[i] = int(getattr(req, "kv_committed_len", 0) or 0)

        req_pool_idx = getattr(req, "req_pool_idx", None)
        if req_pool_idx is None:
            continue

        start = int(getattr(req, "cache_protected_len", 0) or 0)
        end = int(getattr(req, "kv_allocated_len", 0) or 0)
        if end <= start:
            continue

        try:
            idxs = req_to_token[req_pool_idx, start:end].to(dtype=torch.int64, copy=False)
        except Exception:
            continue
        if idxs.numel() == 0:
            continue

        pids = (idxs * block_mem_size) // page_size
        try:
            unique_pids, counts = torch.unique(pids, return_counts=True)
        except Exception:
            unique_pids = torch.unique(pids)
            counts = torch.ones_like(unique_pids, dtype=torch.int64)

        try:
            pids_list = unique_pids.detach().cpu().tolist()
            counts_list = counts.detach().cpu().tolist()
        except Exception:
            continue

        for pid, cnt in zip(pids_list, counts_list):
            pid_i = int(pid)
            if pid_i in excluded_pages:
                continue
            if pid_i not in allocated_by_page:
                continue
            required_reqs_by_page[pid_i].add(i)
            freeable_blocks_by_page[pid_i] += int(cnt)

    # Add requests required to unlock locked radix nodes on each page.
    tree_cache = getattr(batch, "tree_cache", None)
    root_node = getattr(tree_cache, "root_node", None) if tree_cache is not None else None
    if root_node is not None:
        # Map radix nodes to the request indices that lock them.
        node_id_to_node: dict[int, Any] = {}
        node_id_to_reqs: dict[int, set[int]] = defaultdict(set)
        for i, req in enumerate(reqs):
            node = getattr(req, "last_node", None)
            while node is not None and node is not root_node:
                nid = int(id(node))
                node_id_to_node[nid] = node
                node_id_to_reqs[nid].add(i)
                node = getattr(node, "parent", None)

        node_pages_cache: dict[int, list[int]] = {}
        for nid, req_set in node_id_to_reqs.items():
            node = node_id_to_node.get(nid)
            if node is None:
                continue
            if int(getattr(node, "lock_ref", 0) or 0) <= 0:
                continue
            val = getattr(node, "value", None)
            if val is None:
                continue

            pages = node_pages_cache.get(nid)
            if pages is None:
                try:
                    ids = val.to(dtype=torch.int64, copy=False)
                except Exception:
                    continue
                pids = (ids * block_mem_size) // page_size
                try:
                    unique_pids = torch.unique(pids)
                except Exception:
                    continue
                try:
                    pages = [int(x) for x in unique_pids.detach().cpu().tolist()]
                except Exception:
                    continue
                node_pages_cache[nid] = pages

            for pid_i in pages:
                if pid_i in excluded_pages:
                    continue
                if pid_i not in allocated_by_page:
                    continue
                required_reqs_by_page[pid_i].update(req_set)

    # Precompute per-page metadata for deterministic, low-overhead greedy selection.
    page_meta: dict[int, tuple[set[int], int, int, int, int, tuple[str, ...]]] = {}
    # Value: (req_set, allocated, freeable_blocks, can_free_direct, total_cost, rid_key)
    reqset_page_count: dict[frozenset[int], int] = defaultdict(int)
    for pid_i, req_set in required_reqs_by_page.items():
        if pid_i in excluded_pages:
            continue
        allocated = int(allocated_by_page.get(pid_i, 0))
        if allocated <= 0:
            continue
        freeable = int(freeable_blocks_by_page.get(pid_i, 0))
        can_free_direct = 1 if freeable >= allocated else 0
        total_cost = sum(int(req_cost.get(j, 0)) for j in req_set)
        rid_key = tuple(sorted(req_rid.get(j, str(j)) for j in req_set))
        page_meta[pid_i] = (set(req_set), allocated, freeable, can_free_direct, total_cost, rid_key)
        reqset_page_count[frozenset(req_set)] += 1

    if not page_meta:
        return []

    selected_pages: list[int] = []
    selected_reqs: set[int] = set()

    for _ in range(int(pages_needed)):
        best_key: tuple[int, int, int, int, int, int, int, tuple[str, ...]] | None = None
        best_pid: int | None = None
        best_req_set: set[int] | None = None

        for pid_i, (
            req_set,
            allocated,
            freeable,
            can_free_direct,
            total_cost,
            rid_key,
        ) in page_meta.items():
            if pid_i in selected_pages:
                continue
            additional = req_set - selected_reqs
            additional_count = len(additional)
            additional_cost = sum(int(req_cost.get(j, 0)) for j in additional)

            ratio_scaled = (freeable * 1_000_000) // max(int(allocated), 1)
            group_size = int(reqset_page_count.get(frozenset(req_set), 1))

            # Sort key:
            #   1) prefer pages that are freed by retract alone
            #   2) fewer *additional* retractions (greedy set cover)
            #   3) prefer request-sets that unlock more pages (cheap coverage heuristic)
            #   4) lower *additional* recompute cost
            #   5) fewer total retractions for this page
            #   6) higher direct-freeable ratio (less reliance on later evict)
            #   7) lower total recompute cost
            #   8) stable tie-breakers
            key = (
                -int(can_free_direct),
                int(additional_count),
                -int(group_size),
                int(additional_cost),
                int(len(req_set)),
                -int(ratio_scaled),
                int(total_cost),
                int(pid_i),
                rid_key,
            )
            if best_key is None or key < best_key:
                best_key = key
                best_pid = int(pid_i)
                best_req_set = req_set

        if best_pid is None or best_req_set is None:
            break
        selected_pages.append(best_pid)
        selected_reqs.update(best_req_set)

    if not selected_pages or not selected_reqs:
        return []

    return sorted(selected_reqs, key=lambda j: req_rid.get(j, str(j)))


def _retract_indices_from_batch(
    scheduler: Any,
    batch: Any,
    retract_indices: list[int],
) -> Any:
    if not retract_indices:
        return batch

    reqs = list(getattr(batch, "reqs", []) or [])
    if not reqs:
        return batch

    retracted_reqs: list[Any] = []
    keep_set = set(range(len(reqs)))
    for idx in retract_indices:
        idx_i = int(idx)
        if idx_i < 0 or idx_i >= len(reqs):
            continue
        if idx_i not in keep_set:
            continue
        keep_set.remove(idx_i)
        # Keep-set size is the remaining number of requests after this retraction.
        marker_state = _mark_req_retracting(reqs[idx_i])
        try:
            batch.release_req(idx_i, len(keep_set), scheduler.server_args)
            retracted_reqs.append(reqs[idx_i])
        except Exception:
            keep_set.add(idx_i)
            continue
        finally:
            _restore_req_retracting(reqs[idx_i], marker_state)

    batch.filter_batch(keep_indices=sorted(keep_set))
    batch.batch_is_full = False

    # Put retracted requests back to the scheduler queue.
    for req in retracted_reqs:
        try:
            scheduler._add_request_to_queue(req, is_retracted=True)
        except Exception:
            pass

    return batch


def _try_update_session_schedule_stats(
    scheduler: Any,
    recv_req: Any,
    *,
    eviction_enabled: bool = True,
    scheduling_enabled: bool = True,
) -> None:
    """Best-effort stats update from the previous request in the session."""
    try:
        session_params = getattr(recv_req, "session_params", None)
        session_id = request_session_id(recv_req)
        if not session_id:
            return
        tree_cache = getattr(scheduler, "tree_cache", None)
        if tree_cache is not None:
            _bind_session_tp_size(scheduler)
            ensure_session_first_request_time(tree_cache, session_id)
            # The next turn is only materialized here; it may still wait in
            # SGLang's queue for a long time.  Do not release the completion
            # or PL protection yet.  The session scheduler releases it at the
            # actual admission safe point, after the request enters
            # ``can_run_list``.  Releasing on arrival caused a queued request
            # to lose its prefix while it was waiting under 100-worker load.
            # Opportunistically sweep protections for other sessions; this is
            # O(1) amortized in steady state.
            if eviction_enabled:
                sweep_expired_protection(tree_cache)
            # A backend call using the same session has now materialized.
            # Refine the existing completion bridge before any admission or
            # eviction decision can discard it while the request is queued.
            mark_materialized_semantic_session(tree_cache, session_id)
            # Notify the admission controller BEFORE stats-update early-returns.
            # stats-update needs ``prev_req`` which doesn't exist on the first
            # turn; admission only needs session_id + input_len, so run it
            # unconditionally here to cover first-turn arrivals too.
            if scheduling_enabled:
                input_ids = getattr(recv_req, "input_ids", None)
                input_len = len(input_ids) if input_ids else 0
                if input_len <= 0:
                    input_len = int(getattr(recv_req, "input_token_len", 0) or 0)
                update_admission_on_arrival(tree_cache, session_id, input_len)
        if not (eviction_enabled or scheduling_enabled):
            return
        if tree_cache is None:
            return
        prev_req = None
        # Legacy incremental sessions may explicitly name a parent request.
        # Full-prompt ownership sessions instead consume scalar completion
        # feedback; never synthesize session_params, which would append text.
        if not getattr(recv_req, "session_id", None):
            sessions = getattr(scheduler, "sessions", None) or getattr(
                scheduler, "session_controller", {}
            )
            session = sessions.get(session_id) if sessions else None
            rid = (
                session_params.get("rid")
                if isinstance(session_params, dict)
                else getattr(session_params, "rid", None)
            )
            req_nodes = getattr(session, "req_nodes", {}) or {}
            prev_req = getattr(req_nodes.get(rid), "req", None)
        update_session_stats_on_arrival(
            tree_cache,
            session_id,
            prev_req,
            cur_req=recv_req,
            now=_decision_time(tree_cache),
        )
    except Exception:
        logger.warning("Failed to update session schedule stats", exc_info=True)


def _bind_session_tp_size(scheduler: Any) -> None:
    """Expose scheduler TP width even for a native Radix allocator."""
    cache = getattr(scheduler, "tree_cache", None)
    tp_size = getattr(scheduler, "tp_size", None)
    if tp_size is None:
        ps = getattr(scheduler, "ps", None)
        tp_size = getattr(ps, "tp_size", None) if ps is not None else None
    if cache is not None and tp_size is not None:
        cache._kvcached_runtime_tp_size = max(1, int(tp_size))


class SchedulerPatch(VersionAwarePatch, BasePatch):
    """Patch Scheduler with shrink handling and session lifecycle cleanup."""

    library = "sglang"
    target_module = "sglang.srt.managers.scheduler"
    target_class = "Scheduler"
    patch_name = "scheduler_patch"

    def apply(self, sched_mod: types.ModuleType) -> bool:
        if not self.initialize_version_info():
            return False
        return self.patch_scheduler(sched_mod)

    @version_range(SGLANG_ALL_RANGE)
    def patch_scheduler(self, sched_mod: types.ModuleType) -> bool:
        Scheduler = self._get_target_class(sched_mod)
        if Scheduler is None:
            return False

        if self._is_already_patched(Scheduler, "__kvcached_scheduler_patch__"):
            return True

        shrink_enabled = is_feature_enabled(FEATURE_SHRINK)
        ownership_enabled = is_feature_enabled(FEATURE_SESSION_OWNERSHIP)
        eviction_enabled = is_feature_enabled(FEATURE_SESSION_EVICTION)
        scheduling_enabled = is_feature_enabled(FEATURE_SESSION_SCHEDULING)
        # NOTE: Observability needs the same `update_running_batch`
        # hook for completion + batch + latency stats, even when shrink is off.
        # Coupling completion-tracking to shrink was the same class of bug as
        # F1 (ServingInfoWriter coupled to elastic_memory): users running
        # `KVCACHED_PATCH_FEATURES=session,observability` saw arrival_count
        # advance but completion_count / batch_count / avg_batch_latency_us
        # stayed at 0, breaking throughput_rps/batch_rate_bps.
        observability_enabled = is_feature_enabled(FEATURE_OBSERVABILITY)
        budget_terminal_enabled = is_feature_enabled(FEATURE_AME_BUDGET_TERMINAL)
        state_stamp_enabled = is_feature_enabled(FEATURE_AME_STATE_STAMP)
        semantic_retention_enabled = is_feature_enabled(FEATURE_AME_SEMANTIC_RETENTION)
        cmm_prefill_budget_enabled = _cmm_prefill_budget_enabled()
        # Per-call wall-clock instrumentation is useful while diagnosing a
        # CMM hook, but admission is a scheduler hot path (hundreds of calls
        # per second).  Capture the opt-in once at patch installation instead
        # of reading an environment variable on every native iteration.
        control_hook_timing_enabled = _env_flag(
            "KVCACHED_AME_CONTROL_HOOK_TIMING", False
        )

        patched_any = False
        AbortReq = getattr(sched_mod, "AbortReq", None)
        CloseSessionReqInput = getattr(sched_mod, "CloseSessionReqInput", None)
        if cmm_prefill_budget_enabled:
            _patch_prefill_adder_budget_properties(getattr(sched_mod, "PrefillAdder", None))

        # Opening an empty session is also the token-free wakeup for passive
        # state-stamp requests when a component has no inference batch.  The
        # handler is scheduler-owned, so the same coherent-state requirement
        # holds as in update_running_batch.
        if ownership_enabled or state_stamp_enabled:
            original_open_session = getattr(Scheduler, "open_session", None)
            if original_open_session is not None and not self._is_already_patched(
                original_open_session
            ):

                def _wrapped_open_session(self, recv_req: Any):
                    result = original_open_session(self, recv_req)
                    if ownership_enabled and getattr(result, "success", False):
                        session_id = getattr(result, "session_id", None)
                        refresh_scheduler_session_timeout(self, session_id)
                        if session_debug_enabled():
                            logger.debug("session_opened session_id=%s", session_id)
                    if state_stamp_enabled:
                        _serve_ame_state_stamps_at_safe_point(self)
                    return result

                self._mark_as_patched(_wrapped_open_session)
                setattr(Scheduler, "open_session", _wrapped_open_session)
                patched_any = True

        # Session feature: refresh timeout + update schedule stats on generate.
        if ownership_enabled or observability_enabled:
            original_handle_generate = getattr(Scheduler, "handle_generate_request", None)
            if original_handle_generate is not None and not self._is_already_patched(
                original_handle_generate
            ):

                def _wrapped_handle_generate(self, recv_req: Any):
                    # Update session schedule stats from the previous request.
                    if eviction_enabled or scheduling_enabled:
                        _try_update_session_schedule_stats(
                            self,
                            recv_req,
                            eviction_enabled=eviction_enabled,
                            scheduling_enabled=scheduling_enabled,
                        )
                    session_id = request_session_id(recv_req)
                    result = original_handle_generate(self, recv_req)

                    # Track arrival for ServingInfo. Lazy-init writer (F1).
                    if enable_kvcached():
                        from kvcached.integration.sglang.interfaces import (
                            _ensure_serving_writer,
                            get_serving_writer,
                        )

                        writer = get_serving_writer() or _ensure_serving_writer()
                        if writer is not None:
                            writer.record_arrival()

                    if (
                        ownership_enabled
                        and session_id
                        and session_id in getattr(self, "sessions", {})
                    ):
                        refresh_scheduler_session_timeout(self, session_id)
                        tree_cache = getattr(self, "tree_cache", None)
                        if tree_cache is not None and (eviction_enabled or scheduling_enabled):
                            try:
                                ensure_session_first_request_time(
                                    tree_cache,
                                    session_id,
                                    now=_decision_time(tree_cache),
                                )
                            except Exception:
                                pass
                        if session_debug_enabled():
                            logger.debug(
                                "session_request_seen session_id=%s rid=%s",
                                session_id,
                                getattr(recv_req, "rid", None),
                            )
                    return result

                self._mark_as_patched(_wrapped_handle_generate)
                setattr(Scheduler, "handle_generate_request", _wrapped_handle_generate)
                patched_any = True

        # Session feature: abort active requests, clear KV metadata + stats on close.
        if ownership_enabled:
            original_close_session = getattr(Scheduler, "close_session", None)
            if original_close_session is not None and not self._is_already_patched(
                original_close_session
            ):

                def _wrapped_close_session(self, recv_req: Any):
                    session_id = getattr(recv_req, "session_id", None)
                    session = getattr(self, "sessions", {}).get(session_id)
                    seen_rids: set[str] = set()
                    live_rids = _scheduler_live_request_ids(self)
                    if session is not None:
                        for req_node in list(getattr(session, "req_nodes", {}).values()):
                            req = getattr(req_node, "req", None)
                            rid = getattr(req, "rid", None)
                            if rid is None or rid in seen_rids:
                                continue
                            if (
                                str(rid) in live_rids
                                and getattr(req, "finished_reason", None) is None
                            ):
                                seen_rids.add(str(rid))
                    if AbortReq is not None:
                        for rid in seen_rids:
                            self.abort_request(AbortReq(rid=rid))
                    tree_cache = getattr(self, "tree_cache", None)
                    if tree_cache is not None and session_id and eviction_enabled:
                        # Any explicit retirement must first release the
                        # completion-gap lock held by this session.
                        release_session_protection(tree_cache, session_id)
                    if tree_cache is not None and session_id and semantic_retention_enabled:
                        release_semantic_session_protection(tree_cache, session_id)
                    cleared_nodes = None
                    retirement = None
                    if (
                        tree_cache is not None
                        and session_id
                        and eviction_enabled
                        and _env_flag("KVCACHED_AME_RETIRE_ON_SESSION_CLOSE", False)
                    ):
                        try:
                            retirement = retire_session_cache(tree_cache, session_id)
                            cleared_nodes = retirement["metadata_cleared_nodes"]
                            logger.info(
                                "[ame-retire] %s",
                                json.dumps(
                                    retirement,
                                    sort_keys=True,
                                    separators=(",", ":"),
                                ),
                            )
                        except Exception:
                            logger.exception(
                                "Failed to retire session cache for %s",
                                session_id,
                            )
                    else:
                        clear_fn = getattr(
                            tree_cache,
                            "_kvcached_clear_session_metadata",
                            None,
                        )
                        if callable(clear_fn):
                            try:
                                cleared_nodes = clear_fn(session_id)
                            except Exception:
                                logger.exception(
                                    "Failed to clear session metadata for %s",
                                    session_id,
                                )
                    # Clear optional local-policy state.  Ownership metadata
                    # above is always cleared; these controllers are ablatable.
                    if (
                        tree_cache is not None
                        and session_id
                        and (eviction_enabled or scheduling_enabled)
                    ):
                        try:
                            if eviction_enabled:
                                release_session_protection(tree_cache, session_id)
                            if scheduling_enabled:
                                clear_admission_session(tree_cache, session_id)
                            # Update global EMA session length before clearing stats.
                            stats = get_session_stats(tree_cache, session_id)
                            if stats.request_count > 0:
                                update_ema_session_length(tree_cache, stats.request_count)
                            clear_session_stats(tree_cache, session_id)
                        except Exception:
                            pass
                    expire_at = getattr(self, "_kvcached_session_expire_at", None)
                    if expire_at is not None and session_id is not None:
                        expire_at.pop(session_id, None)
                    if session_debug_enabled():
                        logger.debug(
                            "session_closed session_id=%s aborted_rids=%s cleared_nodes=%s",
                            session_id,
                            sorted(seen_rids),
                            cleared_nodes,
                        )
                    return original_close_session(self, recv_req)

                self._mark_as_patched(_wrapped_close_session)
                setattr(Scheduler, "close_session", _wrapped_close_session)
                patched_any = True

        # Shared scheduler boundary: session timeout sweep + shrink target apply.
        # Registered if either feature is enabled; internal logic is gated per-feature.
        original_get_next = getattr(Scheduler, "get_next_batch_to_run", None)
        if original_get_next is not None and not self._is_already_patched(original_get_next):

            def _wrapped_get_next_batch_to_run(self, *args: Any, **kwargs: Any):
                if eviction_enabled or scheduling_enabled:
                    _bind_session_tp_size(self)
                    if not scheduling_enabled and getattr(self, "tree_cache", None) is not None:
                        advance_session_clock(self.tree_cache)
                # Session feature: close expired sessions before scheduling new work.
                if ownership_enabled and CloseSessionReqInput is not None:
                    expired_session_ids = pop_expired_session_ids(self)
                    if expired_session_ids and session_debug_enabled():
                        logger.debug(
                            "session_timeout_sweep closing_session_ids=%s",
                            expired_session_ids,
                        )
                    for session_id in expired_session_ids:
                        try:
                            self.close_session(CloseSessionReqInput(session_id=session_id))
                        except Exception:
                            logger.exception("Failed to close expired session %s", session_id)

                # Shrink feature: apply external resize target at the scheduler boundary.
                if shrink_enabled and enable_kvcached():
                    try:
                        tree_cache = getattr(self, "tree_cache", None)
                        allocator = (
                            getattr(tree_cache, "token_to_kv_pool_allocator", None)
                            if tree_cache
                            else None
                        )
                        kvcached_allocator = (
                            getattr(allocator, "kvcached_allocator", None) if allocator else None
                        )
                        if semantic_retention_enabled and tree_cache is not None:
                            # Stage the target-bound private selection before
                            # shrink can evict it.  A growth plan remains
                            # fail-closed until its larger budget exists.
                            _reconcile_ame_retention_at_safe_point(self)
                        _maybe_apply_tp_resize_target(self, kvcached_allocator)
                        if (
                            semantic_retention_enabled
                            and tree_cache is not None
                            and kvcached_allocator is not None
                            and bool(getattr(kvcached_allocator, "in_shrink", False))
                        ):
                            # Provisional completion leases are deliberately
                            # outside the exact target plan.  They yield once
                            # a shrink proves that the idle residual capacity
                            # is no longer available.
                            clear_provisional_semantic_session_protection(tree_cache)
                    except Exception:
                        pass

                # Reconcile the logical component budget with the minimum
                # capacity that can be physically realized on every TP rank.
                # This fixed scheduler boundary is shared by all ranks; the
                # allocator hot path only reads the cached absolute ceiling.
                if cmm_prefill_budget_enabled and enable_kvcached():
                    try:
                        tree_cache = getattr(self, "tree_cache", None)
                        token_allocator = (
                            getattr(tree_cache, "token_to_kv_pool_allocator", None)
                            if tree_cache is not None
                            else None
                        )
                        kvcached_allocator = (
                            getattr(token_allocator, "kvcached_allocator", None)
                            if token_allocator is not None
                            else None
                        )
                        _maybe_sync_tp_physical_capacity(
                            self,
                            token_allocator,
                            kvcached_allocator,
                        )
                    except Exception:
                        logger.warning(
                            "TP physical-capacity synchronization failed",
                            exc_info=True,
                        )

                # Experimental AME causal boundary: publish component-owned
                # convergence only after the existing resize safe point.  It
                # never turns a timeout or a controller-side write into a
                # terminal.  Rank-zero-only until a TP aggregate is defined.
                if budget_terminal_enabled and enable_kvcached() and _safe_rank() == 0:
                    try:
                        tree_cache = getattr(self, "tree_cache", None)
                        allocator = (
                            getattr(tree_cache, "token_to_kv_pool_allocator", None)
                            if tree_cache
                            else None
                        )
                        kvcached_allocator = (
                            getattr(allocator, "kvcached_allocator", None) if allocator else None
                        )
                        from kvcached.integration.sglang.ame_budget_terminal import (
                            observe_component_budget_terminal,
                            observe_component_reclaim_intent,
                        )

                        observe_component_budget_terminal(self, kvcached_allocator)
                        # A reclaim intent changes only the CMM's admission
                        # ceiling.  Apply it before an action-grade state
                        # stamp so the stamp closes the same drain state that
                        # the controller just requested.
                        observe_component_reclaim_intent(
                            self, kvcached_allocator
                        )
                    except Exception:
                        logger.warning("AME budget terminal observation failed", exc_info=True)

                # Experimental AME F0 boundary: service explicit read-only
                # state requests at the same scheduler safe point.  This path
                # owns no timer, admission decision, or budget callback.
                if state_stamp_enabled and enable_kvcached() and _safe_rank() == 0:
                    _serve_ame_state_stamps_at_safe_point(self)

                # Semantic retention is reconciled above, before resize, on
                # every TP rank.  Never repeat this state-mutating operation
                # on rank zero after the (rank-zero-only) state stamp: a long
                # stamp can cross the retention timer boundary and make only
                # rank zero change radix lock refs, eventually producing a TP
                # scheduler/model-collective deadlock.

                # Session admission controller: periodic capacity reconcile.
                # Throttled internally; cheap when admission is disabled.
                if scheduling_enabled:
                    tree_cache = getattr(self, "tree_cache", None)
                    if tree_cache is not None:
                        try:
                            periodic_admission_check(
                                tree_cache,
                                getattr(self, "waiting_queue", None),
                            )
                        except Exception:
                            logger.debug("periodic_admission_check failed", exc_info=True)

                if enable_kvcached():
                    _maybe_reopen_empty_prefill_admission(self)

                result = original_get_next(self, *args, **kwargs)
                _tp_batch_guard(self, result, "post_get_next_batch_to_run")

                # Update serving stats (pending count + flush accumulators).
                # NOTE: F1 fix — lazy-init the writer when missing
                # so observability works without elastic_memory. The writer is
                # a process-local singleton; first scheduler tick on TP rank 0
                # will create it, subsequent ticks reuse it.
                if enable_kvcached():
                    from kvcached.integration.sglang.interfaces import (
                        _ensure_serving_writer,
                        get_serving_writer,
                    )

                    writer = get_serving_writer()
                    if writer is None:
                        writer = _ensure_serving_writer()
                    if writer is not None:
                        waiting_queue = getattr(self, "waiting_queue", [])
                        pending = len(waiting_queue)
                        writer.update(pending)

                return result

            self._mark_as_patched(_wrapped_get_next_batch_to_run)
            setattr(Scheduler, "get_next_batch_to_run", _wrapped_get_next_batch_to_run)
            patched_any = True

        # Shrink feature: finish/unblock shrink before prefill allocation.
        if shrink_enabled or cmm_prefill_budget_enabled:
            original_get_new_batch_prefill = getattr(Scheduler, "get_new_batch_prefill", None)
            if original_get_new_batch_prefill is not None and not self._is_already_patched(
                original_get_new_batch_prefill
            ):

                def _wrapped_get_new_batch_prefill(self, *args: Any, **kwargs: Any):
                    def _call_original_with_tp_budget():
                        marker = _install_tp_prefill_budget_override(self)
                        try:
                            result = original_get_new_batch_prefill(
                                self, *args, **kwargs
                            )
                            return result
                        finally:
                            _restore_tp_prefill_budget_override(marker)

                    if not enable_kvcached():
                        return _call_original_with_tp_budget()

                    # Dynamic GMM capacity is adapted into SGLang's native
                    # PrefillAdder budget.  The original session admission
                    # state machine remains the sole admission authority and
                    # the native AddReqResult remains the commit point.
                    try:
                        tree_cache = getattr(self, "tree_cache", None)
                        allocator = (
                            getattr(tree_cache, "token_to_kv_pool_allocator", None)
                            if tree_cache
                            else None
                        )
                        kvcached_allocator = (
                            getattr(allocator, "kvcached_allocator", None) if allocator else None
                        )
                        # Resize target is already applied by get_next_batch_to_run.
                        # Here we only handle the in-progress shrink if needed.
                        if (
                            shrink_enabled
                            and kvcached_allocator is not None
                            and getattr(kvcached_allocator, "in_shrink", False)
                            and getattr(kvcached_allocator, "target_num_blocks", None)
                        ):
                            target_num_blocks = int(kvcached_allocator.target_num_blocks)
                            block_mem_size = int(kvcached_allocator.block_mem_size)
                            new_mem_size = int(target_num_blocks * block_mem_size)
                            page_allocator = kvcached_allocator.page_allocator
                            target_num_pages = int(new_mem_size // int(page_allocator.page_size))

                            inuse_before = int(page_allocator.get_num_inuse_pages())

                            _best_effort_evict_unlocked_pages(kvcached_allocator, target_num_pages)

                            if int(page_allocator.get_num_inuse_pages()) > target_num_pages:
                                running_batch = getattr(self, "running_batch", None)
                                if running_batch is not None and not running_batch.is_empty():
                                    retract_indices = _choose_retract_indices_for_pages(
                                        running_batch, kvcached_allocator, target_num_pages
                                    )
                                    if retract_indices:
                                        self.running_batch = _retract_indices_from_batch(
                                            self, running_batch, retract_indices
                                        )
                                        _best_effort_evict_unlocked_pages(
                                            kvcached_allocator, target_num_pages
                                        )
                                        try:
                                            kvcached_allocator.resize(new_mem_size)
                                        except Exception:
                                            pass

                            inuse_after = int(page_allocator.get_num_inuse_pages())

                            if _safe_rank() == 0:
                                running_bs = (
                                    self.running_batch.batch_size()
                                    if getattr(self, "running_batch", None) is not None
                                    else 0
                                )
                                logger.debug(
                                    "[shrink-retract/prefill] "
                                    f"inuse_pages={inuse_after} "
                                    f"target_pages={target_num_pages} "
                                    f"running_bs={running_bs}"
                                )

                            # Stale-shrink detection
                            if inuse_after >= inuse_before and inuse_after > target_num_pages:
                                _stale = getattr(kvcached_allocator, "_shrink_stale_count", 0) + 1
                                kvcached_allocator._shrink_stale_count = _stale
                                _STALE_LIMIT = 20
                                if _stale >= _STALE_LIMIT:
                                    if _safe_rank() == 0:
                                        logger.warning(
                                            f"[shrink-stuck] No progress for {_stale} cycles "
                                            f"(inuse={inuse_after} target={target_num_pages}). "
                                            f"Trying hard cache reset."
                                        )
                                    if _best_effort_hard_reset_for_shrink(
                                        self,
                                        kvcached_allocator,
                                        new_mem_size,
                                        target_num_pages,
                                    ):
                                        return _call_original_with_tp_budget()
                                    if _safe_rank() == 0:
                                        logger.warning(
                                            f"[shrink-stuck] Hard reset unavailable/failed "
                                            f"(inuse={inuse_after} target={target_num_pages}). "
                                            f"Trying retract-all reset."
                                        )
                                    if _best_effort_hard_reset_for_shrink(
                                        self,
                                        kvcached_allocator,
                                        new_mem_size,
                                        target_num_pages,
                                        retract_running=True,
                                    ):
                                        return _call_original_with_tp_budget()
                                    if _safe_rank() == 0:
                                        inuse_now = int(page_allocator.get_num_inuse_pages())
                                        logger.warning(
                                            f"[shrink-stuck] Retract-all reset unavailable/failed "
                                            f"(inuse={inuse_now} target={target_num_pages}). "
                                            f"Force-finishing shrink at current level."
                                        )
                                    try:
                                        inuse_now = int(page_allocator.get_num_inuse_pages())
                                        if inuse_now <= int(target_num_pages):
                                            cur_mem = int(new_mem_size)
                                        else:
                                            cur_mem = int(inuse_now * int(page_allocator.page_size))
                                        kvcached_allocator.resize(cur_mem)
                                    except Exception:
                                        pass
                                    kvcached_allocator.in_shrink = False
                                    kvcached_allocator._shrink_stale_count = 0
                                    return _call_original_with_tp_budget()
                            else:
                                kvcached_allocator._shrink_stale_count = 0

                            # Block new prefills while shrink is in progress.
                            if getattr(kvcached_allocator, "in_shrink", False):
                                # Let available_size() gate admission instead of
                                # blocking the whole in_shrink window: it caps at
                                # (target - alloced) blocks (0 when at/over
                                # target), so prefill resumes as soon as decode
                                # frees a block below target and never admits
                                # past the shrink ceiling. TP=1 only; TP>1 or
                                # disabled keeps the hard block.
                                if not _admit_to_target_active(self):
                                    return None
                    except Exception:
                        pass

                    # The original PrefillAdder/session-admission path owns
                    # the decision and commit.  The installed rem_* property
                    # adapter merely makes that native path observe the
                    # component's current dynamic budget; there is no second
                    # scheduler-wide CMM admission gate here.
                    chunked_req = getattr(self, "chunked_req", None)
                    chunked_snapshot = (
                        None
                        if chunked_req is None
                        else _snapshot_chunked_req(chunked_req)
                    )
                    try:
                        result = _call_original_with_tp_budget()
                    except _CMMDeferredChunkAdmission:
                        # SGLang has already refreshed the continuation's
                        # next-round input, but assignment back to
                        # ``self.chunked_req`` has not occurred.  Preserve
                        # that request and stop the entire admission pass;
                        # admitting unrelated requests here would corrupt the
                        # native chunk/batch metadata contract.
                        if chunked_req is not None and chunked_snapshot is not None:
                            _restore_chunked_req(chunked_req, chunked_snapshot)
                        result = None
                    return result

                self._mark_as_patched(_wrapped_get_new_batch_prefill)
                setattr(Scheduler, "get_new_batch_prefill", _wrapped_get_new_batch_prefill)
                patched_any = True

        # Mixed update_running_batch wrapper:
        # - Shrink feature: retract selected requests to free whole pages.
        # - Observability: record per-step completion + batch + latency stats.
        # NOTE: F1-followup — completion tracking used to live
        # only inside this hook gated on shrink_enabled. Users who ran with
        # `KVCACHED_PATCH_FEATURES=session,observability` (no shrink) lost
        # all completion / batch / latency stats, which made
        # ServingSnapshot.throughput_rps and batch_rate_bps stay 0 forever.
        # Register the wrapper if EITHER feature wants it; gate the
        # shrink-specific allocator manipulation on shrink_enabled inside.
        if shrink_enabled or observability_enabled or scheduling_enabled:
            original_update_running_batch = getattr(Scheduler, "update_running_batch", None)
            if original_update_running_batch is not None and not self._is_already_patched(
                original_update_running_batch
            ):

                def _wrapped_update_running_batch(self, batch, *args: Any, **kwargs: Any):
                    if not enable_kvcached() or batch is None or batch.is_empty():
                        return original_update_running_batch(self, batch, *args, **kwargs)

                    if scheduling_enabled:
                        # Install once per concrete ScheduleBatch class.  The
                        # wrapper is O(1) after installation and only marks
                        # the request while upstream performs a real native
                        # decode retraction.
                        _ensure_native_retraction_marker(batch)

                    # Record start time for latency measurement (ServingInfo)
                    import time

                    _t0 = time.monotonic()

                    # NOTE: F5 followup — capture batch size BEFORE
                    # calling the original method. SGLang's update_running_batch
                    # filters finished reqs out of batch.reqs in-place via
                    # batch.filter_batch(), so reading batch.reqs AFTER returns
                    # only UNfinished reqs and `newly_finished` was always 0.
                    # Compute the delta on batch_size() instead, which reflects
                    # the actual number of reqs removed (= finished) this step.
                    initial_bs = int(batch.batch_size())

                    tree_cache = getattr(batch, "tree_cache", None) or getattr(
                        self, "tree_cache", None
                    )
                    allocator = (
                        getattr(tree_cache, "token_to_kv_pool_allocator", None)
                        if tree_cache
                        else None
                    )
                    kvcached_allocator = (
                        getattr(allocator, "kvcached_allocator", None) if allocator else None
                    )

                    if semantic_retention_enabled and tree_cache is not None:
                        available = _safe_int_call(allocator, "available_size")
                        evictable = _safe_int_call(tree_cache, "evictable_size")
                        if (
                            available is not None
                            and evictable is not None
                            and available <= 0
                            and evictable <= 0
                        ):
                            # An already-admitted decode may need one more KV
                            # slot.  Completion-event bridges are provisional
                            # and may be preempted incrementally, but the exact
                            # PL plan is stable until a new plan/budget epoch.
                            # Native retraction remains the fallback when the
                            # provisional bridge cannot free capacity.
                            preempt_provisional_semantic_session_protection(
                                tree_cache, required_tokens=1
                            )

                    # Shrink feature: retract pages while in-shrink. Only run
                    # if BOTH shrink is enabled AND we have a kvcached
                    # allocator (i.e., elastic_memory is in play). When only
                    # observability is enabled this branch is skipped and we
                    # fall through to the post-step completion accounting.
                    if shrink_enabled and kvcached_allocator is not None:
                        if getattr(kvcached_allocator, "in_shrink", False) and getattr(
                            kvcached_allocator, "target_num_blocks", None
                        ):
                            target_num_blocks = int(kvcached_allocator.target_num_blocks)
                            block_mem_size = int(kvcached_allocator.block_mem_size)
                            new_mem_size = int(target_num_blocks * block_mem_size)
                            page_allocator = kvcached_allocator.page_allocator
                            target_num_pages = int(new_mem_size // int(page_allocator.page_size))

                            _best_effort_evict_unlocked_pages(kvcached_allocator, target_num_pages)

                            if int(page_allocator.get_num_inuse_pages()) > target_num_pages:
                                retract_indices = _choose_retract_indices_for_pages(
                                    batch, kvcached_allocator, target_num_pages
                                )
                                if retract_indices:
                                    batch = _retract_indices_from_batch(
                                        self, batch, retract_indices
                                    )
                                    _best_effort_evict_unlocked_pages(
                                        kvcached_allocator, target_num_pages
                                    )
                                    try:
                                        kvcached_allocator.resize(new_mem_size)
                                    except Exception:
                                        pass

                            if _safe_rank() == 0:
                                logger.debug(
                                    "[shrink-retract] "
                                    f"inuse_pages={page_allocator.get_num_inuse_pages()} "
                                    f"target_pages={target_num_pages} "
                                    f"batch_size={batch.batch_size()}"
                                )

                    result = original_update_running_batch(self, batch, *args, **kwargs)

                    # Track completion for ServingInfo
                    # Measure inference latency (user chose: pure inference latency)
                    elapsed_us = int((time.monotonic() - _t0) * 1_000_000)

                    # Count newly finished requests in this step. Use the
                    # delta on batch_size() (initial - final) to reflect
                    # batch.filter_batch()'s in-place removal of finished
                    # reqs, since batch.reqs no longer contains them post-call.
                    final_bs = int(batch.batch_size())
                    newly_finished = max(0, initial_bs - final_bs)

                    # Record completion if any requests finished in this step.
                    # Lazy-init writer (F1).
                    if newly_finished > 0:
                        from kvcached.integration.sglang.interfaces import (
                            _ensure_serving_writer,
                            get_serving_writer,
                        )

                        writer = get_serving_writer() or _ensure_serving_writer()
                        if writer is not None:
                            writer.record_completion(newly_finished, elapsed_us)

                    return result

                self._mark_as_patched(_wrapped_update_running_batch)
                setattr(Scheduler, "update_running_batch", _wrapped_update_running_batch)
                patched_any = True

        if patched_any:
            self._mark_as_patched(Scheduler, "__kvcached_scheduler_patch__")
        return patched_any
