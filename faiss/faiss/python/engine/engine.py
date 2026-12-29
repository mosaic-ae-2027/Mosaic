# generator initialization built upon FlashRAG
import atexit
import logging
import math
import signal
import sys
import warnings
from abc import ABC, abstractmethod
from collections import defaultdict, deque
from concurrent.futures import Future
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, FrozenSet, Iterable, List, Optional, Tuple, Union
import json
import mmap
import os
import struct
import threading
import uuid
from pathlib import Path
import faiss
import time
import numpy as np
from weakref import WeakKeyDictionary

from ..heterag import HeteragConfig, HeteragSearchAdapter
from ..literag import LiteragConfig, LiteragSearchAdapter
from ..utils import *

logger = logging.getLogger(__name__)
from .encoder import Encoder, STEncoder
from .scheduler import (
    BaseScheduler,
    SchedulerRequest,
    SchedulingContext,
    FifoScheduler,
    RoundRobinScheduler,
    RequestTiming,
    _ScheduleProfileLogger,
    _RequestTraceLogger,
)
from .placement import (
    get_placement_strategy,
    NonePlacementStrategy,
    ProfileBFDPlacementStrategy,
)
from ._rwlock import make_search_lock


# NOTE: Thread-local state used by InfUMA shrink safety (see
# docs/infuma_shrink_safety_AUDIT.md §2.1 / INV-TLS-*).
#
# The C++ pool eviction callback registered at engine.py:~3720 is invoked
# from TWO distinct contexts that we must disambiguate in Python:
#
#   * Case A (search's own auto_fetch alloc): the same search thread that
#     holds ``engine._search_lock.reader()`` calls into the pool allocator,
#     which invokes our Python callback. We must NOT try to acquire writer
#     because RWLock is non-reentrant (see docs/cpu_offload_highrps_AUDIT.md
#     §3.4); instead, we execute the eviction directly since the single-worker
#     AsyncBatchingController means no other reader can race us.
#
#   * Case B (pollLoop / InfUMA-triggered shrink): a separate thread that
#     holds NO Python lock calls our callback. Here we MUST acquire
#     ``writer(timeout_s=...)`` to serialize with in-flight search; on
#     timeout we defer via ``_pending_shrink_bytes`` and let the next search
#     completion drain it.
#
# We use a module-level ``threading.local`` so any engine instance can
# distinguish the two cases. The TLS fields are set by the reader context
# wrapper in ``_batch_search_preencoded``.
_TLS = threading.local()


def _enter_search_reader(engine=None, probe_ids=None):
    """Mark the current thread as 'holding the engine reader lock'.

    INV-TLS-1: must be paired with ``_exit_search_reader`` via try/finally.
    INV-INFLIGHT-1: optional ``probe_ids`` records the union of the batch's
    probe-list IDs (from cluster_hints) so eviction can keep them on GPU.
    """
    _TLS.in_search_reader = True
    if probe_ids is not None:
        try:
            _TLS.current_batch_probe_ids = frozenset(int(p) for p in probe_ids)
        except Exception:
            _TLS.current_batch_probe_ids = frozenset()
    else:
        _TLS.current_batch_probe_ids = frozenset()


def _exit_search_reader():
    """Clear the reader-context TLS flags.

    INV-TLS-1: always called; safe to call even if _enter_search_reader was
    not (cleans up to default state).
    """
    _TLS.in_search_reader = False
    _TLS.current_batch_probe_ids = frozenset()


def _current_thread_holds_search_reader() -> bool:
    """INV-TLS-2: True iff the caller's thread is inside a reader context
    established by ``_enter_search_reader`` on this engine."""
    return bool(getattr(_TLS, "in_search_reader", False))


def _current_thread_batch_probe_ids() -> "frozenset[int]":
    """INV-TLS-3: returns the frozen probe-id set for the current batch, or
    an empty frozenset if no reader context is active."""
    return getattr(_TLS, "current_batch_probe_ids", None) or frozenset()


class EngineError(RuntimeError):
    pass


class AsyncNotEnabledError(EngineError):
    pass


class AsyncAlreadyEnabledError(EngineError):
    pass


class AsyncShutdownError(EngineError):
    pass


class EvictionPolicyError(EngineError):
    pass


class _BackendLfuPolicy:
    """Backend-driven LFU-style eviction based on probe_count."""

    def select_eviction_candidate(
        self, stats: Dict[int, Dict[str, int]], protected: set
    ) -> Optional[int]:
        candidate: Optional[int] = None
        candidate_freq: Optional[int] = None
        for lid, s in stats.items():
            if lid in protected:
                continue
            freq = int(s.get("probe_count", 0))
            if candidate is None or freq < candidate_freq or (
                freq == candidate_freq and lid < candidate
            ):
                candidate = lid
                candidate_freq = freq
        return candidate


class _BackendLruPolicy:
    """Backend-driven LRU-style eviction based on last_probe_ts."""

    def select_eviction_candidate(
        self, stats: Dict[int, Dict[str, int]], protected: set
    ) -> Optional[int]:
        candidate: Optional[int] = None
        candidate_ts: Optional[int] = None
        for lid, s in stats.items():
            if lid in protected:
                continue
            ts = int(s.get("last_probe_ts", 0))
            if candidate is None or ts < candidate_ts or (
                ts == candidate_ts and lid < candidate
            ):
                candidate = lid
                candidate_ts = ts
        return candidate


# NOTE: Per-session IVF list activation footprint with EWMA decay.
#
# Tracks which IVF lists each active agent session has touched, so that the
# eviction policy can preserve a "protect set" of hot lists during pool shrink
# (driven externally by InfUMA / kvcached pressure).
#
# EWMA (vs. sliding window) is used to bound memory and let the protect set
# decay automatically when a session goes silent: each per-list score is
# decayed multiplicatively by `decay_per_record` on every record_batch() call,
# then incremented for hit list ids. A `top_k_per_session` hard cap prevents
# the union from covering most of the nlist when sessions probe broadly.
#
# Lifecycle: footprint entries are pruned for sessions that have been idle
# longer than `idle_timeout_s` (no record_batch in that window).
#
# Thread-safety: a single internal lock protects all mutating operations.
# Reads (`get_protect_set`) take the lock briefly and return a frozenset
# snapshot.
class SessionClusterFootprint:
    def __init__(
        self,
        *,
        ewma_alpha: float = 0.3,
        idle_timeout_s: float = 60.0,
        top_k_per_session: int = 32,
        prune_below: float = 1e-3,
    ):
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")
        if idle_timeout_s <= 0:
            raise ValueError("idle_timeout_s must be > 0")
        if top_k_per_session <= 0:
            raise ValueError("top_k_per_session must be > 0")

        self._alpha = float(ewma_alpha)
        self._decay = 1.0 - self._alpha
        self._idle_timeout_s = float(idle_timeout_s)
        self._top_k = int(top_k_per_session)
        self._prune_below = float(prune_below)

        self._footprint: Dict[str, Dict[int, float]] = {}
        self._last_active: Dict[str, float] = {}
        self._lock = threading.Lock()

    def record_batch(
        self,
        session_id: str,
        list_ids,
        now: float,
        weight: float = 1.0,
    ) -> None:
        """Record that ``session_id`` touched ``list_ids`` at time ``now``.

        ``weight`` < 1.0 is intended for lower-confidence predictive signals
        whose signal is less reliable than confirmed search hits.
        """
        if not session_id or list_ids is None:
            return
        # Coerce to a list of ints; tolerate ndarrays / iterables.
        try:
            lids = [int(x) for x in list_ids]
        except Exception:
            return
        if not lids:
            return

        with self._lock:
            scores = self._footprint.get(session_id)
            if scores is None:
                scores = {}
                self._footprint[session_id] = scores
            # EWMA: decay all existing entries, then add weight to hit lists.
            for lid in list(scores.keys()):
                scores[lid] *= self._decay
                if scores[lid] < self._prune_below:
                    del scores[lid]
            for lid in lids:
                scores[lid] = scores.get(lid, 0.0) + self._alpha * float(weight)
            self._last_active[session_id] = float(now)

    def gc_idle_sessions(self, now: float) -> int:
        """Evict sessions whose last_active is older than idle_timeout_s.

        Returns the number of sessions pruned.
        """
        threshold = float(now) - self._idle_timeout_s
        with self._lock:
            stale = [
                sid for sid, ts in self._last_active.items() if ts < threshold
            ]
            for sid in stale:
                self._footprint.pop(sid, None)
                self._last_active.pop(sid, None)
            return len(stale)

    def get_protect_set(self, now: Optional[float] = None) -> FrozenSet[int]:
        """Return the union of top-K hot lists across active sessions.

        ``now`` (optional) triggers a GC pass before computing the union, so
        long-idle sessions stop contributing protection.
        """
        if now is not None:
            self.gc_idle_sessions(now)
        with self._lock:
            protect = set()
            for scores in self._footprint.values():
                if not scores:
                    continue
                if len(scores) <= self._top_k:
                    protect.update(scores.keys())
                else:
                    # Pick top-K by score; ties broken arbitrarily (k is small).
                    top = sorted(
                        scores.items(), key=lambda kv: kv[1], reverse=True
                    )[: self._top_k]
                    protect.update(lid for lid, _ in top)
            return frozenset(protect)

    def session_count(self) -> int:
        with self._lock:
            return len(self._footprint)


# NOTE: Session-aware eviction wrapper.
#
# Three-tier filtering on top of a base policy (LRU/LFU):
#   Tier 1: cold list ∧ NOT in protect_set  -> evict (base order)
#   Tier 2: cold list ∧ in protect_set      -> evict but with penalty
#   Tier 3: hot  list ∧ in protect_set      -> only when Tiers 1+2 are empty
#
# "Cold" vs "hot" is defined relative to the median probe_count of all
# unprotected eligible lists in the snapshot; this avoids importing extra
# tunables and keeps the policy self-contained.
#
# Lists in ``protected`` (the in-flight batch's list ids) are NEVER chosen,
# regardless of tier.
#
# When the footprint is empty (no sessions tracked), behavior collapses to
# the base policy — graceful degradation guarantee.
class SessionAwareEvictionPolicy:

    def __init__(
        self,
        base_policy,
        footprint: SessionClusterFootprint,
        global_popularity=None,              # A1 handle (optional)
        session_cluster_registry=None,       # A6 handle (optional)
    ):
        if base_policy is None:
            raise ValueError("base_policy must not be None")
        if footprint is None:
            raise ValueError("footprint must not be None")
        self._base = base_policy
        self._footprint = footprint
        # NOTE: V3 augment: A1 + A6 handles default to None so that
        # the 2-arg construction remains backward-compatible (INV-POLICY-1).
        self._global_pop = global_popularity
        self._cluster_reg = session_cluster_registry

    def _get_protect_set(self) -> FrozenSet[int]:
        """Merged protect set: per-session footprint ∪ global_hot ∪ group_pool.

        INV-POLICY-2: when both augment handles are None, returns exactly
        ``self._footprint.get_protect_set()`` (V2 behavior).
        """
        protect = set(self._footprint.get_protect_set())
        if self._global_pop is not None:
            protect |= self._global_pop.get_hot_set()
        if self._cluster_reg is not None:
            # Conservative: union all groups (no session-context dependency).
            protect |= self._cluster_reg.get_all_group_protect()
        return frozenset(protect)

    @staticmethod
    def _median_probe_count(stats: Dict[int, Dict[str, int]]) -> float:
        if not stats:
            return 0.0
        counts = sorted(int(s.get("probe_count", 0)) for s in stats.values())
        n = len(counts)
        mid = n // 2
        if n % 2 == 1:
            return float(counts[mid])
        return (counts[mid - 1] + counts[mid]) / 2.0

    def select_eviction_candidate(
        self,
        stats: Dict[int, Dict[str, int]],
        protected: set,
    ) -> Optional[int]:
        protect_set = self._get_protect_set()

        # Empty merged protect set -> pure base policy (graceful degradation).
        if not protect_set:
            return self._base.select_eviction_candidate(stats, protected)

        # Tier 1: not protected. Run the base policy on a filtered view.
        tier1 = {
            lid: s for lid, s in stats.items()
            if lid not in protected and lid not in protect_set
        }
        if tier1:
            victim = self._base.select_eviction_candidate(tier1, set())
            if victim is not None:
                return victim

        # Compute hot/cold cutoff from the full eligible set so the threshold
        # is meaningful even when Tier 1 is empty.
        eligible = {
            lid: s for lid, s in stats.items() if lid not in protected
        }
        if not eligible:
            return None
        threshold = self._median_probe_count(eligible)

        # Tier 2: protected but cold (probe_count <= median).
        tier2 = {
            lid: s for lid, s in eligible.items()
            if lid in protect_set
            and int(s.get("probe_count", 0)) <= threshold
        }
        if tier2:
            victim = self._base.select_eviction_candidate(tier2, set())
            if victim is not None:
                return victim

        # Tier 3: protected and hot — last resort to keep shrink making progress.
        tier3 = {
            lid: s for lid, s in eligible.items() if lid in protect_set
        }
        if tier3:
            return self._base.select_eviction_candidate(tier3, set())

        return None


# NOTE: Session-Aware V3 / A5: unified V-score eviction policy.
#
# Replaces the base_policy's score function (probe_count / last_probe_ts)
# with a linear combination:
#
#     V(l) = α · log(1 + probe_count(l))
#          + β · 1[l ∈ protect_set]
#          + γ · hint_weight(l)
#
# Two variants:
#   * _UnifiedScorePolicy — flat: argmin V(l) over all non-`protected` lists.
#     Good for "pure V-score" evaluation, but may over-penalize protected
#     clusters when |protect_set| is very small.
#
#   * _SessionAwareUnifiedScorePolicy — hybrid: inherits the 3-tier filter
#     structure of SessionAwareEvictionPolicy but ranks each tier's candidates
#     by V instead of base_policy.score. Recommended default for production
#     because Tier-1 (non-protected) gets drained first, preventing the
#     "stack-negative-interaction" observed in V3 ablation (REPORT_V3 Sec. 6.3).
#
# Graceful degradation (INV-A5-2): when footprint / global_pop / hint_weight
# are all empty, V(l) = α · log(1 + probe_count) which is monotonic in probe_count
# → behavior equivalent to _BackendLfuPolicy.


class _UnifiedScorePolicy:
    """A5 flat unified-score eviction policy (`cluster_policy_type = "unified_score"`)."""

    def __init__(
        self,
        footprint=None,
        global_popularity=None,
        session_cluster_registry=None,
        hint_weight_getter=None,
        alpha_lfu: float = 0.4,
        beta_protect: float = 0.4,
        gamma_hint: float = 0.2,
    ):
        self._footprint = footprint
        self._global_pop = global_popularity
        self._cluster_reg = session_cluster_registry
        self._hint_weight = hint_weight_getter or (lambda lid: 0.0)
        self._alpha = float(alpha_lfu)
        self._beta = float(beta_protect)
        self._gamma = float(gamma_hint)

    def _merged_protect_set(self) -> FrozenSet[int]:
        protect = set()
        if self._footprint is not None:
            protect |= set(self._footprint.get_protect_set())
        if self._global_pop is not None:
            protect |= self._global_pop.get_hot_set()
        if self._cluster_reg is not None:
            protect |= self._cluster_reg.get_all_group_protect()
        return frozenset(protect)

    def _score(
        self,
        lid: int,
        stats_entry: Dict[str, int],
        protect_set: FrozenSet[int],
    ) -> float:
        lfu = float(stats_entry.get("probe_count", 0))
        lfu_term = math.log1p(lfu)
        protect_term = 1.0 if lid in protect_set else 0.0
        hint_term = float(self._hint_weight(lid))
        return (
            self._alpha * lfu_term
            + self._beta * protect_term
            + self._gamma * hint_term
        )

    def select_eviction_candidate(
        self,
        stats: Dict[int, Dict[str, int]],
        protected: set,
    ) -> Optional[int]:
        protect_set = self._merged_protect_set()
        # Graceful degradation (INV-A5-2): no session signal → pure LFU order.
        cand = [lid for lid in stats.keys() if lid not in protected]
        if not cand:
            return None
        return min(
            cand,
            key=lambda lid: (
                self._score(lid, stats[lid], protect_set),
                lid,  # deterministic tie-break
            ),
        )


class _SessionAwareUnifiedScorePolicy(SessionAwareEvictionPolicy):
    """A5 3-tier + V-score ranking (`cluster_policy_type = "session_aware_unified_score"`).

    Recommended production default: keeps SessionAwareEvictionPolicy's Tier
    filter (non-protected drained first, then protected-cold, then
    protected-hot) but ranks candidates inside each tier by V(l) instead of
    the base_policy's score.  This avoids the V3-observed stack negative
    interaction (see REPORT_V3 Sec. 6.3) while retaining the continuous V signal.
    """

    def __init__(
        self,
        footprint: SessionClusterFootprint,
        global_popularity=None,
        session_cluster_registry=None,
        hint_weight_getter=None,
        alpha_lfu: float = 0.4,
        beta_protect: float = 0.4,
        gamma_hint: float = 0.2,
    ):
        # Inherit 3-tier structure; we do NOT use the base_policy's select()
        # so pass the simplest possible base (_BackendLfuPolicy is fine but
        # we override the tier ranking via _score).
        super().__init__(
            base_policy=_BackendLfuPolicy(),
            footprint=footprint,
            global_popularity=global_popularity,
            session_cluster_registry=session_cluster_registry,
        )
        self._hint_weight = hint_weight_getter or (lambda lid: 0.0)
        self._alpha = float(alpha_lfu)
        self._beta = float(beta_protect)
        self._gamma = float(gamma_hint)

    def _score(
        self,
        lid: int,
        stats_entry: Dict[str, int],
        protect_set: FrozenSet[int],
    ) -> float:
        lfu_term = math.log1p(float(stats_entry.get("probe_count", 0)))
        protect_term = 1.0 if lid in protect_set else 0.0
        hint_term = float(self._hint_weight(lid))
        return (
            self._alpha * lfu_term
            + self._beta * protect_term
            + self._gamma * hint_term
        )

    def select_eviction_candidate(
        self,
        stats: Dict[int, Dict[str, int]],
        protected: set,
    ) -> Optional[int]:
        protect_set = self._get_protect_set()

        # Tier 1: non-protected → V-score rank.
        tier1 = {
            lid: s for lid, s in stats.items()
            if lid not in protected and lid not in protect_set
        }
        if tier1:
            return min(
                tier1.keys(),
                key=lambda lid: (self._score(lid, tier1[lid], protect_set), lid),
            )

        eligible = {lid: s for lid, s in stats.items() if lid not in protected}
        if not eligible:
            return None
        threshold = self._median_probe_count(eligible)

        # Tier 2: protected ∧ probe_count ≤ median → V-score rank.
        tier2 = {
            lid: s for lid, s in eligible.items()
            if lid in protect_set
            and int(s.get("probe_count", 0)) <= threshold
        }
        if tier2:
            return min(
                tier2.keys(),
                key=lambda lid: (self._score(lid, tier2[lid], protect_set), lid),
            )

        # Tier 3: protected ∧ hot → last-resort V-score rank.
        tier3 = {
            lid: s for lid, s in eligible.items() if lid in protect_set
        }
        if tier3:
            return min(
                tier3.keys(),
                key=lambda lid: (self._score(lid, tier3[lid], protect_set), lid),
            )
        return None


# NOTE: ServingInfo SHM writer for InfUMA-facing serving stats.
# Creates a separate 64-byte POSIX SHM segment at /dev/shm/faiss_serving_info_{device}.
# Layout matches infuma SERVING_INFO_FIELDS protocol contract: 8 x int64 = 64 bytes.
# Field ownership: InfUMA writes serving_enabled + sample_interval_ms (offset 0-15);
# Engine writes arrival_count..last_update_ts_us (offset 16-63).
class _ServingStatsWriter:
    """Writes serving performance stats to SHM for InfUMA consumption.

    Sole SHM data-region writer is the internal publisher thread. Cadence is
    governed by ``sample_interval_ms`` written by InfUMA into the SHM control
    region; FAISS reads it on every publisher tick. ``record_arrival`` and
    ``record_completion`` only update intra-process accumulators (lock-protected)
    and are invoked from request/controller threads.
    """

    SHM_SIZE = 64  # 8 x int64
    _DATA_FMT = "=qqqqqq"  # 6 data fields at offset 16-63
    _CTRL_FMT = "=qq"  # 2 control fields at offset 0-15

    _PUBLISHER_POLL_S = 0.05  # 20 Hz tick; actual publish governed by SHM interval_ms
    _DEBUG_LOG_INTERVAL_S = 5.0  # collapse ServingInfo debug log to one line per 5s

    def __init__(
        self,
        device_id: int = 0,
        pending_count_getter: Optional[Callable[[], int]] = None,
        default_interval_ms: int = 1000,
    ):
        self._device_id = device_id
        self._shm_path = f"/dev/shm/faiss_serving_info_{device_id}"
        self._fd: int = -1
        self._mm: Optional[mmap.mmap] = None
        self._lock = threading.Lock()

        # In-memory accumulators (protected by self._lock)
        self._arrival_count: int = 0
        self._completion_count: int = 0
        self._batch_count: int = 0
        self._last_batch_latency_us: int = 0

        # Publisher thread state (publisher thread only — no lock needed)
        self._last_write_ts_us: int = 0
        self._pending_count_getter: Optional[Callable[[], int]] = pending_count_getter
        self._default_interval_ms: int = max(50, int(default_interval_ms))
        self._publisher_stop = threading.Event()
        self._publisher_thread: Optional[threading.Thread] = None

        # Debug-log throttle (publisher thread only — no lock needed)
        self._last_debug_log_mono: float = 0.0
        self._last_logged_arrival: int = 0
        self._last_logged_completion: int = 0

        self._open()

    def _open(self) -> None:
        """Create (or reopen) the SHM segment, zero-initialized."""
        fd = os.open(self._shm_path, os.O_CREAT | os.O_RDWR, 0o666)
        os.ftruncate(fd, self.SHM_SIZE)
        self._fd = fd
        self._mm = mmap.mmap(fd, self.SHM_SIZE)
        # Zero-initialize all fields
        self._mm.seek(0)
        self._mm.write(b"\x00" * self.SHM_SIZE)
        self._mm.flush()

    def close(self) -> None:
        """Close mmap, fd, and unlink the SHM segment."""
        self.stop_publisher()
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = -1
        try:
            os.unlink(self._shm_path)
        except OSError:
            pass

    def set_pending_count_getter(self, getter: Optional[Callable[[], int]]) -> None:
        """Set the callable the publisher thread uses to read live pending depth."""
        self._pending_count_getter = getter

    def start_publisher(self) -> None:
        """Spin up the SHM publisher thread.

        The publisher is the sole writer of the SHM data region; it polls at
        ``_PUBLISHER_POLL_S`` and rate-limits actual writes to whatever
        ``sample_interval_ms`` InfUMA has written into the SHM control region.
        Idempotent.
        """
        if self._publisher_thread is not None and self._publisher_thread.is_alive():
            return
        self._publisher_stop.clear()
        self._publisher_thread = threading.Thread(
            target=self._publisher_loop,
            name=f"FaissServingPublisher-{self._device_id}",
            daemon=True,
        )
        self._publisher_thread.start()

    def stop_publisher(self) -> None:
        """Signal the publisher thread to exit and join it. Idempotent."""
        self._publisher_stop.set()
        thread = self._publisher_thread
        self._publisher_thread = None
        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

    def _publisher_loop(self) -> None:
        while not self._publisher_stop.is_set():
            try:
                getter = self._pending_count_getter
                pending = max(0, int(getter())) if getter is not None else 0
                self.update(pending)
            except Exception:
                logger.debug(
                    "Faiss serving publisher tick failed device=%s",
                    self._device_id,
                    exc_info=True,
                )
            self._publisher_stop.wait(timeout=self._PUBLISHER_POLL_S)

    def record_arrival(self, work_units: int = 1) -> None:
        """Increment the local-component arrival counter."""
        count = max(0, int(work_units))
        with self._lock:
            self._arrival_count += count

    def record_completion(self, batch_size: int, latency_us: int) -> None:
        """Record batch completion. Called from _process_batch() (controller thread)."""
        with self._lock:
            self._completion_count += batch_size
            self._batch_count += 1
            self._last_batch_latency_us = latency_us

    def _read_control_fields(self) -> tuple:
        """Read InfUMA-written control fields (serving_enabled, sample_interval_ms)."""
        if self._mm is None:
            return (0, 0)
        self._mm.seek(0)
        data = self._mm.read(16)
        return struct.unpack(self._CTRL_FMT, data)

    def update(
        self,
        pending_count: int,
        *,
        force: bool = False,
        reason: str = "periodic",
    ) -> None:
        """Flush accumulators to SHM, throttled by SHM-driven sample_interval_ms.

        After the publisher-thread refactor, the publisher is the only normal
        caller; ``force`` is retained as an API hatch for tests/diagnostics.
        Cadence is set by InfUMA via the SHM control region; FAISS re-reads it
        on every call so changes take effect within one tick.
        """
        if self._mm is None:
            return

        enabled, interval_ms = self._read_control_fields()
        if enabled == 0:
            return
        effective_ms = int(interval_ms) if int(interval_ms) > 0 else self._default_interval_ms

        pending_count = max(0, int(pending_count))
        now_us = int(time.monotonic() * 1_000_000)
        if not force and self._last_write_ts_us > 0:
            elapsed_us = now_us - self._last_write_ts_us
            if elapsed_us < effective_ms * 1000:
                return

        with self._lock:
            arrival = self._arrival_count
            completion = self._completion_count
            batch = self._batch_count
            latency = self._last_batch_latency_us

        # Write data fields at offset 16 (arrival_count..last_update_ts_us)
        self._mm.seek(16)
        self._mm.write(struct.pack(
            self._DATA_FMT,
            arrival,
            completion,
            pending_count,
            batch,
            latency,
            now_us,
        ))
        self._mm.flush()
        self._last_write_ts_us = now_us
        self._maybe_debug_log(
            arrival, completion, pending_count, batch, latency, effective_ms,
        )

    def _maybe_debug_log(
        self,
        arrival: int,
        completion: int,
        pending_count: int,
        batch: int,
        latency: int,
        effective_interval_ms: int,
    ) -> None:
        """Emit ServingInfo debug log at most once per 5s and only on progress."""
        if not logger.isEnabledFor(logging.DEBUG):
            return
        if (
            arrival == self._last_logged_arrival
            and completion == self._last_logged_completion
        ):
            return
        now_mono = time.monotonic()
        if now_mono - self._last_debug_log_mono < self._DEBUG_LOG_INTERVAL_S:
            return
        in_flight = max(0, arrival - completion)
        inferred_running = max(0, in_flight - pending_count)
        logger.debug(
            "ServingInfo update device=%s arrival=%d completion=%d "
            "pending=%d in_flight=%d inferred_running=%d batch=%d "
            "latency_us=%d interval_ms=%d",
            self._device_id,
            arrival,
            completion,
            pending_count,
            in_flight,
            inferred_running,
            batch,
            latency,
            effective_interval_ms,
        )
        self._last_logged_arrival = arrival
        self._last_logged_completion = completion
        self._last_debug_log_mono = now_mono


@dataclass
class EmbeddingInfo:
    """Container for per-query embedding and cluster profiling data."""
    query_emb: list = field(default_factory=list)
    centroid_idx: list = field(default_factory=list)
    centroid_distance: list = field(default_factory=list)
    topk_score: list = field(default_factory=list)
    largest_cluster: list = field(default_factory=list)
    doc_idx: list = field(default_factory=list)
    retrieval_score: list = field(default_factory=list)

    def update(self, **kwargs):
        for key, value in kwargs.items():
            current = getattr(self, key)
            if isinstance(value, np.ndarray):
                current.extend(value.tolist())
            elif isinstance(value, list):
                current.extend(value)
            else:
                current.append(value)


@dataclass
class FaissEnginConfig(BaseConfig):
    """Config for all engines."""
    index_type: str
    index_path: str
    corpus_path: str

    retrieval_method: str
    retrieval_topk: int
    retrieval_batch_size: int
    retrieval_query_max_length: int
    retrieval_use_fp16: bool
    retrieval_pooling_method: str

    return_embedding: bool
    larger_topk: int

    use_sentence_transformer: bool

    # GPU Config
    eviction_policy: str
    eviction_max_attempts: int

    # IVF Config
    nprobe: int

    # Optional (must follow all required fields for dataclass)
    retrieval_model_path: Optional[str] = None

    # Async / scheduler config (optional, kept backward compatible)
    async_enabled: bool = False
    async_scheduler_type: str = "fifo"  # fifo|round_robin|priority|session_fair|dynamic_session_fair_v1
    async_scheduler_params: Dict[str, Any] = field(default_factory=dict)
    async_max_batch_size: Optional[int] = None
    async_max_wait_ms: int = 0
    async_step_interval_ms: int = 0
    async_queue_size: int = 1024
    async_idle_sleep_s: float = 0.01

    # Eviction tuning (optional)
    # GPU memory / miss-policy tuning (optional)
    # gpu_watermark_high controls the maximum fraction of IVF lists that we
    # allow to reside on GPU before proactively evicting to preserve headroom
    # in the GPU memory pool for auto-fetch traffic.
    gpu_memory_policy: str = "none"  # "none" | "static_topk" | "dynamic_watermark"
    gpu_memory_target_fraction: float = 0.0
    gpu_watermark_high: float = 0.0
    gpu_miss_policy: str = "error"  # "error" | "auto_fetch" | "cpu_offload"
    gpu_no_copy_evict: bool = True

    # Multi-GPU build (optional)
    # When enabled, Engine will move the CPU index to GPU(s) at runtime.
    # The default remains CPU-only to preserve backward compatibility.
    gpu_enabled: bool = False
    gpu_ngpu: int = 0
    gpu_devices: Optional[List[int]] = None
    gpu_shard: bool = True
    gpu_shard_type: int = 5
    gpu_common_ivf_quantizer: bool = True
    gpu_use_cuvs: bool = False

    # NOTE: IVF placement strategy for initial GPU loading.
    # Controls which IVF clusters are proactively loaded to GPU at startup.
    # Supported strategies:
    #   "none"      : do not preload any IVF lists (Pool starts empty).
    #   "random"    : randomly sample IVF lists until the memory pool is full.
    #   "largest"   : load largest IVF lists first using BFD algorithm.
    #   "frequency" : load IVF lists ordered by historical access frequency.
    # Also accepts BasePlacementStrategy instance for custom strategies.
    gpu_ivf_placement_strategy: Optional[Any] = "none"  # str | BasePlacementStrategy
    # Extra kwargs forwarded to strategy constructor when spec is a string.
    gpu_ivf_placement_params: Dict[str, Any] = field(default_factory=dict)
    # NOTE: Explicit GPU pool reservation size in bytes.
    # -1 = auto (elastic IVF capacity, chunk-aligned). 0 = empty elastic pool.
    # Budget unification: this is the *elastic budget* (pool-only, does NOT
    # include fixed device overhead). Fixed overhead is tracked in SHM
    # fixed_size (offset 32) and updated as persistent allocations change.
    gpu_pool_size_bytes: int = -1

    # NOTE: Override TemporaryMemoryBuffer (Reserved Memory) size
    # in bytes. This is the fixed cudaMalloc allocation outside the elastic pool
    # that Faiss uses for temporary GPU work (sorting, distance computation).
    # -1 = auto (proportional: min(1.5 GiB, max(128 MiB, totalVRAM * 5%))).
    # 0  = no temp memory (all temp allocs fall back to cudaMalloc at point of use).
    # >0 = explicit bytes override (capped at proportional ceiling by C++).
    # Reducing this frees VRAM for IVF data on small GPUs (10 GiB: 500 MiB vs 1.5 GiB).
    # Must be set BEFORE pool init; plumbed to StandardGpuResources.setTempMemory().
    gpu_temp_memory_bytes: int = -1

    # NOTE: INV-HET-SC-1 — Override PreallocMemoryPool min chunk
    # size in bytes. 0 (default) preserves kDefaultMinChunkSize = 64 MiB (used
    # by `naive` / `ours`). When set >0 (typically = pool size), the pool is
    # allocated as a single contiguous chunk — used by heterag / literag
    # baselines to bypass BFD / chunk-aware placement. See
    # `docs/hedrarag_multigpu_AUDIT.md`. Plumbed to C++ via
    # `StandardGpuResources::setPoolMinChunkSize(bytes)` before
    # `setDeviceMemoryReservation`.
    gpu_pool_chunk_size_bytes: int = 0

    # NOTE: PIN T-7 — Enable pinning of oversized IVF lists
    # (GPU-interleaved size > pool chunk size) to GPU via the bypass-pool
    # `AllocType::PinnedIVFOversized` path (see T-1/T-2/T-3). When True
    # (default), `_chunk_aware_load` (T-5) attempts `pinOversizedList` per
    # oversized list at startup; failures fall back to `gpu_miss_policy`.
    # When False, the legacy skip behavior is preserved verbatim
    # (INV-PIN-8: zero regression), oversized lists remain off-GPU and
    # only reachable via miss policy. MUB cost model (T-6) observes this
    # via the `_pinned_oversized_per_device` cache populated by T-5.
    pin_oversized_ivf_lists: bool = True

    # Embedder GPU placement config (optional)
    # NOTE: Controls which GPU(s) the Embedder model is placed on.
    # When ``embedding_use_cpu`` is True, the encoder always runs on CPU
    # (``embedding_tp_size`` must be 1; do not set embedding_device / embedding_devices).
    # When both embedding_device and embedding_devices are None and embedding_use_cpu
    # is False, the engine auto-selects visible GPU(s) for the encoder.
    embedding_device: Optional[int] = None  # Explicit Embedder GPU device ID; None=auto
    embedding_tp_size: int = 1  # Embedder model parallelism size (1=single GPU)
    embedding_devices: Optional[List[int]] = None  # Explicit GPU list for TP; None=auto
    # When True, run the query encoder on CPU while Faiss IVF may still use GPU(s).
    embedding_use_cpu: bool = False

    # Backend-driven IVF cluster stats / policy (optional)
    cluster_stats_refresh_interval_ms: int = 100
    cluster_policy_type: str = "backend_lfu"  # "backend_lfu" | "backend_lru" | "none"

    # NOTE: Session-aware activation decay.
    #
    # activation_decay_interval (default 64): plumbed to each shard's
    # GpuIndexIVFFlat::setActivationDecayInterval. When >0, every N searches
    # the per-list probe_count is halved, turning LFU into "recent-window LFU"
    # (V2 recommended for tracking workload drift). 0 = disabled (legacy).
    activation_decay_interval: int = 64

    # NOTE: Session-Aware V3 production implementation (see
    # docs/session_aware_v3_AUDIT.md). Three independent feature flags +
    # per-mechanism params dict.  Defaults keep V2 behavior bitwise-identical
    # (INV-STACK-2) so existing tests do not regress.
    #
    # A1 (cross-session hot sharing): maintain a global cluster popularity
    #   EWMA; clusters above θ-percentile join a shared `global_hot_set`
    #   that is unioned into SessionAwareEvictionPolicy's protect set.
    # A6 (session clustering): group sessions by jaccard similarity of
    #   first-query probe set; same-cluster sessions share a footprint pool
    #   union'd into protect set.
    # A5 (unified V-score eviction): replace 2-tier SessionAwareEvictionPolicy
    #   with a single V(l) = α·log(1+probe_count) + β·𝟙[l∈protect] + γ·hint_w
    #   score function. Two variants: "unified_score" (flat) and
    #   "session_aware_unified_score" (3-tier filter + V-rank inside each tier).
    enable_cross_session_hot: bool = False
    global_popularity_params: Dict[str, Any] = field(default_factory=dict)
    # keys: decay, refresh_interval, hot_percentile, prune_below

    enable_session_clustering: bool = False
    session_clustering_params: Dict[str, Any] = field(default_factory=dict)
    # keys: k, min_jaccard_new_cluster, centroid_max_size, group_top_k

    unified_score_params: Dict[str, Any] = field(default_factory=dict)
    # keys: alpha_lfu, beta_protect, gamma_hint

    # NOTE: InfUMA Shrink Safety (see
    # docs/infuma_shrink_safety_AUDIT.md). These tune the Python-side pool
    # eviction callback so it stops racing with in-flight search.
    #
    # shrink_writer_timeout_s (default 0.2): when the callback is triggered
    #   from a non-search thread (pollLoop / InfUMA), we acquire
    #   ``self._search_lock.writer(timeout_s=shrink_writer_timeout_s)`` to
    #   serialize with search. Timeout => defer via _pending_shrink_bytes.
    #   Set to 0 to defer immediately (always; no blocking).
    #   Set to None or negative to block forever (legacy, unsafe for RPS).
    #
    # use_legacy_python_evict_callback (default False): escape hatch back to
    #   the pre-T-3 behavior (bypass TLS + no writer + no defer). Leave
    #   False in production.
    shrink_writer_timeout_s: float = 0.2
    use_legacy_python_evict_callback: bool = False

    # NOTE: HedraRAG plugin config (faithful upstream baseline, refactored 2026-05-02).
    # Reproduces upstream HedraRAG_AE: uniform nprobe_minibatch staged search with
    # heap continuation, CPU/GPU per-cluster split, filler-style speculation, flat qid
    # history. Static onloading is delegated to gpu_ivf_placement_strategy="frequency"
    # (see engine/placement.py FrequencyPlacementStrategy).
    heterag_enabled: bool = False
    heterag_nprobe_minibatch: int = 0
    heterag_reorder_enabled: bool = True
    heterag_history_max_entries: int = 2048
    heterag_cpu_gpu_split_enabled: bool = True
    heterag_spec_total_size: int = 0
    heterag_dispatcher_callback: Optional[Any] = None

    # NOTE: (literag) VectorLiteRAG plugin config (optional, fully disabled by default).
    # NOTE: VectorLiteRAG plugin config (faithful upstream baseline, refactored 2026-05-02).
    # Reproduces upstream non-PQ behavior: single-stage routing via .imap +
    # per-shard threading.Thread + numpy-vectorized routing + SLO-driven
    # background repartition trigger. PQ-specific FastScan optimizations are
    # explicitly out of scope.
    vectorliterag_enabled: bool = False
    vectorliterag_nprobe_minibatch: int = 0
    vectorliterag_swap_stats_enabled: bool = True
    vectorliterag_imap_path: Optional[str] = None
    vectorliterag_ivf_flat_only: bool = True
    vectorliterag_dispatcher_enabled: bool = False
    vectorliterag_dispatcher_callback: Optional[Any] = None
    vectorliterag_slo_target_ms: float = 100.0
    vectorliterag_slo_attainment_threshold: float = 0.9
    vectorliterag_repartition_interval: int = 1000
    vectorliterag_repartition_output_path: Optional[str] = None
    vectorliterag_repartition_gpu_fill_ratio: float = 0.5

    # NOTE: Unified scheduling strategy selector.
    # Supported values: "naive" | "heterag" | "literag" | "ours"
    # - "naive":  Standard IVF search, no staging/reorder.
    # - "heterag": Staged nprobe + history reorder + speculation (HedraRAG).
    # - "literag": Sharded routing via .imap + per-shard threading + SLO-driven repartition (VectorLiteRAG).
    # - "ours":   InfUMA-integrated staged search + SHM IPC coordination.
    # When scheduling_strategy is set, legacy heterag_enabled/vectorliterag_enabled
    # are auto-derived for backward compatibility.
    scheduling_strategy: str = "naive"

    # NOTE: InfUMA-integrated scheduling config ("ours" strategy).
    # These fields are only used when scheduling_strategy="ours".
    ours_ipc_enabled: bool = True
    ours_nprobe_minibatch: int = 0  # 0 = auto derive from nprobe (nprobe // 4)
    ours_reorder_enabled: bool = True
    ours_history_max_entries: int = 2048
    ours_residency_tracking_enabled: bool = True

    # NOTE: Async per-request trace logging config.
    async_trace_enabled: bool = False
    async_trace_output_dir: Optional[str] = None
    async_trace_basename: Optional[str] = None
    async_trace_buffer_size: int = 4096
    async_trace_flush_interval_s: float = 1.0

    # Fixed-budget schedule/hit-rate profiling. This is batch/event scoped and
    # separate from async request trace so request JSONL stays compact.
    schedule_profile_enabled: bool = False
    schedule_profile_log_path: Optional[str] = None
    schedule_profile_buffer_size: int = 4096
    schedule_profile_flush_interval_s: float = 1.0

    # Experimental stable-budget hot/cold swapping. Disabled by default; when
    # enabled a background worker periodically swaps cold resident IVF lists
    # for hot nonresident lists using current activation stats. The worker is
    # strictly maintenance-only and acquires the search writer lock before
    # mutating residency.
    stable_swap_enabled: bool = False
    stable_swap_interval_ms: int = 1000
    stable_swap_max_bytes_per_round: int = 64 * 1024 * 1024
    stable_swap_max_lists_per_round: int = 4
    stable_swap_min_score_gain: float = 1.0
    stable_swap_cooldown_ms: int = 20000
    stable_swap_policy: str = "latency_gain_v1"
    stable_swap_saved_ms_per_probe: float = 10.0
    stable_swap_min_benefit_cost_ratio: float = 2.0
    stable_swap_min_net_gain_ms: float = 100.0
    stable_swap_execute_budget_ms: float = 50.0
    stable_swap_evict_required_enabled: bool = False
    stable_swap_min_evict_fill_ratio: float = 0.9
    stable_swap_min_loaded_to_evicted_ratio: float = 0.7
    stable_swap_max_evict_lists_per_round: int = 2
    stable_swap_max_bytes_per_minute: int = 512 * 1024 * 1024
    stable_swap_max_rounds_per_minute: int = 4
    stable_swap_protect_ms: int = 30000
    stable_swap_hot_candidate_k: int = 64
    stable_swap_cold_candidate_k: int = 32
    stable_swap_min_plan_interval_ms: int = 500
    stable_swap_bootstrap_enabled: bool = False
    stable_swap_bootstrap_duration_s: float = 30.0
    stable_swap_bootstrap_max_batches: int = 8
    stable_swap_bootstrap_max_bytes_total: int = 512 * 1024 * 1024
    stable_swap_bootstrap_max_bytes_per_round: int = 128 * 1024 * 1024
    stable_swap_bootstrap_max_lists_per_round: int = 8
    stable_swap_bootstrap_queue_factor: float = 4.0
    stable_swap_hit_gate_enabled: bool = True
    stable_swap_hit_gate_pause_ratio: float = 0.90
    stable_swap_hit_gate_resume_ratio: float = 0.80
    stable_swap_hit_gate_window_requests: int = 128

    # NOTE: Engine observability sampler — periodic JSONL logger
    # that captures swap (evict/load) deltas, IVF probe-weighted hit rate,
    # chunk-level fragmentation snapshots, and ``compact()`` results. Lives
    # in ``engine/observability.py`` and is read-only relative to engine
    # state (never mutates indexes or pools). Off by default; the launcher
    # script flips it on via FAISS_OBS_ENABLED. Output files are
    # ``<output_dir>/<basename>_{swap,hit_rate,chunk_state,compact}_<YYYYMMDD>.jsonl``.
    observability_enabled: bool = False
    observability_output_dir: Optional[str] = None
    observability_interval_s: float = 5.0
    observability_basename: Optional[str] = None
    # When > 0, the sampler pauses chunk_state/hit_rate/resident periodic
    # records after this many seconds of no request activity (no new
    # arrivals, no completions, no pending work). Per-event swap logs and
    # compact records keep flushing regardless. Set to 0 to always sample.
    observability_idle_pause_s: float = 5.0

    # NOTE: Unix socket server for external admin clients
    # (``faissctl`` and ``InfUMA`` FaissConnector). When enabled the engine
    # exposes ``FaissSocketServer`` on a deterministic path under
    # ``socket_dir``; commands include ping/evicted_lists/evict/load/
    # pool_layout/compact/rebalance. Default on so that ``faissctl ivf
    # status`` works out of the box. Turn off in minimal CPU-only deployments.
    socket_server_enabled: bool = True
    socket_dir: str = "/tmp/infuma"
    socket_component_name: str = "faiss-engine"

    # NOTE: cpu_offload high-RPS optimizations — see
    # docs/cpu_offload_highrps_AUDIT.md (INV-OMP-*, INV-SH-*, INV-CO-*, INV-LO-*).
    # ----------------------------------------------------------------------
    # (A) Per-shard OpenMP thread cap to avoid N×OMP oversubscription when
    # IndexShardsIVF runs shards concurrently and each shard's externalIndex_
    # search forks a full OMP team. Triggers only when gpu_enabled=True AND
    # miss_policy ∈ {cpu_offload, auto_fetch} AND nshard >= 2.
    #   None (default): auto = max(1, os.cpu_count() // nshard)
    #   <= 0          : disabled (do not call faiss.omp_set_num_threads)
    #   > 0           : explicit override
    cpu_offload_omp_threads_per_shard: Optional[int] = None

    # (B) IndexShardsIVF threaded flag (defaults to True = current behavior:
    # shards run in parallel via thread pool, allowing GPU cross-shard overlap).
    # Set False for serial shard execution (each shard's CPU OMP team owns
    # all cores, but loses GPU overlap). Use only when CPU work dominates.
    cpu_offload_shard_threaded: bool = True

    # (C) cpuOffloadSearch_ all-CPU fast-path. When True (default) and a shard
    # has zero GPU-resident lists, bypass partition / dual-search / merge and
    # call externalIndex_->search_preassigned directly. Escape hatch: set
    # False to force the original full path (debugging/A-B test).
    cpu_offload_fastpath_enabled: bool = True

    # CpuOffload calls externalIndex_->search_preassigned directly, bypassing
    # IndexIVF::search's outer query-parallel wrapper. Default to
    # parallel_mode=2 so mixed-path CPU fallback parallelizes across probe
    # lists even when low-RPS batches contain only one or two queries. Set None
    # or -1 to leave unchanged.
    cpu_offload_external_parallel_mode: Optional[int] = 2

    # Experimental: when > 0, mixed CpuOffload skips the GPU side if the
    # partitioned GPU probe fraction falls below this threshold, delegating the
    # full assignment to the CPU backing. Useful for validating low-hit-rate
    # mixed-path overhead.
    cpu_offload_min_gpu_probe_fraction: float = 0.0

    # Mixed-path CpuOffload optimizations. Compact preserves the original probe
    # set while removing side-local padding; overlap runs CPU/GPU side searches
    # concurrently; scratch reuses per-index staging buffers.
    cpu_offload_compact_mixed_enabled: bool = True
    cpu_offload_overlap_mixed_enabled: bool = True
    cpu_offload_scratch_enabled: bool = True

    # (D) Use RWLock for the search/maintenance lock. GPU StandardGpuResources
    # owns a per-device LIFO temporary stack, so concurrent top-level searches
    # sharing one resource can corrupt stack ordering. Default False keeps
    # search calls exclusive; enable only when every concurrent search has an
    # independent GpuResources instance.
    use_rwlock: bool = False

    # Detailed per-search CpuOffload timing. When enabled on GpuIndexIVFFlat
    # shards, C++ records stage-level nanosecond counters and can append one
    # JSONL record per actual request to cpu_offload_profile_log_path.
    cpu_offload_profiling_enabled: bool = False
    cpu_offload_profile_log_path: Optional[str] = None

    # Expand/shrink control-plane profiling. The C++ pool and IVF callbacks
    # read FAISS_SCALE_PROFILE_LOG directly; these fields keep generated
    # launch configs self-describing.
    scale_profile_enabled: bool = False
    scale_profile_log_path: Optional[str] = None


class BaseEngine(ABC):
    """Base engine for all retrievers."""

    def __init__(self, config: BaseConfig):
        self.config = config
        scale_log_path = getattr(config, "scale_profile_log_path", None)
        if bool(getattr(config, "scale_profile_enabled", False)) and scale_log_path:
            try:
                Path(str(scale_log_path)).parent.mkdir(parents=True, exist_ok=True)
                os.environ["FAISS_SCALE_PROFILE_LOG"] = str(scale_log_path)
            except Exception as exc:
                logger.warning(
                    "[ScaleProfile] failed to initialize log path %s: %s",
                    scale_log_path,
                    exc,
                )
        # (D) INV-LO-5: honor FaissEnginConfig.use_rwlock. Configs that lack
        # this field keep the original permissive RWLock default; Faiss GPU
        # opts out through FaissEnginConfig and the guard in FaissEngine.
        self._search_lock = make_search_lock(
            bool(getattr(config, "use_rwlock", True))
        )
        self._async_controller = None
        # NOTE: ServingInfo SHM writer, created by enable_async()
        self._serving_writer: Optional[_ServingStatsWriter] = None
        # NOTE: Per-request search/swap/budget enrichment buffer.
        # Created by __init__ only when ``async_trace_enabled``; used by the
        # controller feedback path (B4) and the gpu_wrappers swap event hook
        # (B2). See docs/exp_request_enrichment_AUDIT.md INV-ENR-7 for the
        # zero-overhead-when-disabled contract.
        self._enrichment_buffer: Optional["RequestEnrichmentBuffer"] = None
        self._schedule_profile_logger: Optional[_ScheduleProfileLogger] = None
        # Startup events such as initial GPU placement happen before the async
        # controller creates the schedule-profile logger. Keep them in memory
        # and flush once the logger exists so placement observability is not
        # silently lost.
        self._pending_schedule_profile_events: List[Dict[str, Any]] = []
        
    @abstractmethod
    def _search(self, query: str, num: int, return_score: bool) -> List[Dict[str, str]]:
        r"""Retrieve topk relevant documents in corpus.

        Return:
            list: contains information related to the document, including:
                contents: used for building index
                title: (if provided)
                text: (if provided)
        """
        pass

    @abstractmethod
    def _batch_search(self, query_list, query_id_list, num, return_score, eval_cache):
        pass

    @abstractmethod
    def _add(self, query: str, return_centroid: bool, retrain: bool):
        pass

    @abstractmethod
    def _batch_add(self, query_list, return_centroid: bool, retrain: bool):
        pass

    def search(self, query: str, num: Optional[int] = None, return_score: bool = False):
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")
        # (D) INV-LO-1: search is a reader path — read-only on engine state
        # (C++ Faiss search is read-only w.r.t. cpuListCache_/deviceListData_).
        # (T-1) INV-TLS-1,2: mark this thread as holding the reader so that a
        # nested eviction callback (Case A) can skip writer acquisition.
        with self._search_lock.reader():
            _enter_search_reader(self)
            try:
                return self._search(query, num=num, return_score=return_score)
            finally:
                _exit_search_reader()

    def batch_search(
        self,
        query_list: List[str],
        num: Optional[int] = None,
        return_score: bool = False,
        eval_cache: bool = False,
    ):
        if query_list is None or len(query_list) == 0:
            raise ValueError("query_list must not be empty")
        # (D) INV-LO-1: reader — see search() above.
        with self._search_lock.reader():
            _enter_search_reader(self)
            try:
                return self._batch_search(
                    query_list=query_list,
                    query_id_list=None,
                    num=num,
                    return_score=return_score,
                    eval_cache=eval_cache,
                )
            finally:
                _exit_search_reader()

    def enable_async(
        self,
        scheduler: BaseScheduler,
        max_queue_size: int = 1024,
        idle_sleep_s: float = 0.01,
        serving_writer: Optional[_ServingStatsWriter] = None,
        trace_logger: Optional[_RequestTraceLogger] = None,
        schedule_logger: Optional[_ScheduleProfileLogger] = None,
    ) -> None:
        if self._async_controller is not None:
            raise AsyncAlreadyEnabledError("async controller already enabled")
        self._serving_writer = serving_writer
        self._async_controller = _AsyncBatchingController(
            engine=self,
            scheduler=scheduler,
            max_queue_size=max_queue_size,
            idle_sleep_s=idle_sleep_s,
            serving_writer=serving_writer,
            trace_logger=trace_logger,
            schedule_logger=schedule_logger,
        )
        self._async_controller.start()
        # Wire the writer's publisher thread now that the scheduler is live.
        # Cadence is governed by SHM sample_interval_ms written by InfUMA.
        if serving_writer is not None:
            scope = os.getenv("FAISS_SERVING_SCOPE", "pipeline").strip().lower()
            if scope not in {"pipeline", "index"}:
                raise ValueError("FAISS_SERVING_SCOPE must be pipeline or index")
            serving_writer.set_pending_count_getter(
                (lambda: 0) if scope == "index" else scheduler.pending_count
            )
            serving_writer.start_publisher()

    def shutdown_async(self, drain: bool = True) -> None:
        stable_swapper = getattr(self, "_stable_swap_worker", None)
        if stable_swapper is not None:
            try:
                stable_swapper.shutdown()
            except Exception:
                pass
            self._stable_swap_worker = None
        if self._async_controller is None:
            return
        # NOTE: Shutdown trace logger before controller to flush
        # any pending records.
        trace_logger = getattr(self._async_controller, "_trace_logger", None)
        schedule_logger = getattr(self._async_controller, "_schedule_logger", None)
        self._async_controller.shutdown(drain=drain)
        if trace_logger is not None:
            trace_logger.shutdown()
        if schedule_logger is not None:
            schedule_logger.shutdown()
            self._schedule_profile_logger = None
        try:
            from .. import gpu_wrappers as _gpu_wrappers
            if hasattr(_gpu_wrappers, "set_profile_swap_event_hook"):
                _gpu_wrappers.set_profile_swap_event_hook(None)
        except Exception:
            pass
        self._async_controller = None
        # NOTE: Cleanup ServingInfo SHM writer
        if self._serving_writer is not None:
            self._serving_writer.close()
            self._serving_writer = None
        # NOTE: B1: clear the per-request enrichment buffer's
        # global registration so subsequent swap events are no-op
        # (INV-ENR-7 zero-overhead path).
        if self._enrichment_buffer is not None:
            from .request_enrichment import set_global_buffer
            set_global_buffer(None)
            self._enrichment_buffer = None

    def _record_schedule_profile_event(self, row: Dict[str, Any]) -> None:
        logger_obj = getattr(self, "_schedule_profile_logger", None)
        if logger_obj is not None:
            logger_obj.record(row)
            return
        pending = getattr(self, "_pending_schedule_profile_events", None)
        if pending is None:
            self._pending_schedule_profile_events = []
            pending = self._pending_schedule_profile_events
        buffered = dict(row)
        buffered.setdefault("buffered_before_logger", True)
        buffered.setdefault("buffered_wall_ts", time.time())
        buffered.setdefault("buffered_steady_ts", time.monotonic())
        pending.append(buffered)

    def _flush_pending_schedule_profile_events(self) -> None:
        logger_obj = getattr(self, "_schedule_profile_logger", None)
        if logger_obj is None:
            return
        pending = list(getattr(self, "_pending_schedule_profile_events", []) or [])
        if not pending:
            return
        self._pending_schedule_profile_events = []
        for row in pending:
            logger_obj.record(row)

    def is_async_enabled(self) -> bool:
        return self._async_controller is not None

    def search_async(
        self,
        query: str,
        num: Optional[int] = None,
        return_score: bool = False,
        source_id: str = "default",
        session_id: Optional[str] = None,
    ) -> Future:
        if self._async_controller is None:
            raise AsyncNotEnabledError("async controller not enabled")
        return self._async_controller.submit(
            query=query,
            num=num,
            return_score=return_score,
            source_id=source_id,
            session_id=session_id,
        )

    def batch_search_async(
        self,
        query_list: List[str],
        num: Optional[int] = None,
        return_score: bool = False,
        source_id: str = "default",
        session_id: Optional[str] = None,
    ) -> List[Future]:
        if query_list is None or len(query_list) == 0:
            raise ValueError("query_list must not be empty")
        futures = []
        for query in query_list:
            futures.append(
                self.search_async(
                    query=query,
                    num=num,
                    return_score=return_score,
                    source_id=source_id,
                    session_id=session_id,
                )
            )
        return futures


class _AsyncBatchingController:
    def __init__(
        self,
        engine: BaseEngine,
        scheduler: BaseScheduler,
        max_queue_size: int,
        idle_sleep_s: float,
        serving_writer: Optional[_ServingStatsWriter] = None,
        trace_logger: Optional[_RequestTraceLogger] = None,
        schedule_logger: Optional[_ScheduleProfileLogger] = None,
    ):
        if max_queue_size <= 0:
            raise ValueError("max_queue_size must be > 0")
        if idle_sleep_s <= 0:
            raise ValueError("idle_sleep_s must be > 0")
        self._engine = engine
        self._scheduler = scheduler
        self._max_queue_size = max_queue_size
        self._idle_sleep_s = idle_sleep_s
        self._shutdown_event = threading.Event()
        self._wake_event = threading.Event()
        self._worker = threading.Thread(target=self._loop, daemon=True)
        # NOTE: Cluster hint cache for IVF-aware scheduling.
        # Keys are SchedulerRequest.id; values are np.ndarray of cluster IDs
        # from quantizer.search. The background hint worker populates it before
        # scheduler.step whenever possible; _ensure_batch_probe_hints remains a
        # late request-trace fallback and is tagged separately.
        self._cluster_hints: Dict[str, Any] = {}
        self._cluster_hint_sources: Dict[str, str] = {}
        self._hint_request_refs: Dict[str, SchedulerRequest] = {}
        self._cluster_hints_lock = threading.RLock()
        self._hint_nprobe: int = getattr(scheduler, 'hint_nprobe', 4)
        self._max_hint_batch: int = max(1, max_queue_size // 4)
        self._hint_worker_enabled = bool(hasattr(scheduler, "hint_nprobe"))
        self._hint_wake_event = threading.Event()
        self._hint_worker = threading.Thread(target=self._hint_worker_loop, daemon=True)
        self._encoder_lock = threading.Lock()
        # NOTE: Optional ServingInfo SHM writer for InfUMA.
        self._serving_writer = serving_writer
        serving_scope = os.getenv("FAISS_SERVING_SCOPE", "pipeline").strip().lower()
        if serving_scope not in {"pipeline", "index"}:
            raise ValueError("FAISS_SERVING_SCOPE must be pipeline or index")
        self._serving_scope = serving_scope
        # NOTE: Optional per-request trace logger.
        self._trace_logger = trace_logger
        self._schedule_logger = schedule_logger
        # Live requests popped from the scheduler and currently being served
        # by the worker. Exposed through /stats so benchmark drivers can wait
        # for a clean idle gap between RPS steps.
        self._processing_count = 0
        self._processing_lock = threading.Lock()
        # Identity-keyed timing sidecar for frozen SchedulerRequest objects.
        self._timing_registry: WeakKeyDictionary = WeakKeyDictionary()
        # NOTE: B4: per-request enrichment dict, keyed by
        # SchedulerRequest.id. _process_batch (B5) populates one entry per
        # request from the batch-level buffer summary; the feedback loop
        # pops + passes to trace_logger.record(). Bounded by in-flight
        # request count; missing keys yield ``None`` which is the
        # backward-compatible path (INV-ENR-4).
        self._per_request_enrichments: Dict[str, "RequestEnrichment"] = {}
        self._agent_turn_lock = threading.Lock()
        self._agent_turn_seq: Dict[str, int] = {}
        self._request_turn_seq: Dict[str, int] = {}
        self._ams_weight_tracker = None
        if os.getenv("AMS_WEIGHT_TRACKING_ENABLE", "").strip().lower() in {
            "1", "true", "yes", "on"
        }:
            from ams import WeightCallTracker

            self._ams_weight_tracker = WeightCallTracker(
                os.getenv(
                    "AMS_INDEX_COMPONENT_ID",
                    os.getenv("AMS_COMPONENT_ID", "vector-index"),
                )
            )

    def start(self) -> None:
        if self._hint_worker_enabled:
            self._hint_worker.start()
        self._worker.start()

    def _add_processing_count(self, delta: int) -> None:
        with self._processing_lock:
            self._processing_count = max(0, self._processing_count + int(delta))

    def stats_snapshot(self) -> Dict[str, Any]:
        try:
            pending = int(self._scheduler.pending_count())
        except Exception:
            pending = 0
        with self._processing_lock:
            processing = int(self._processing_count)
        result = {
            "async_enabled": True,
            "pending_count": pending,
            "processing_count": processing,
            "in_flight_count": pending + processing,
            "max_queue_size": int(self._max_queue_size),
            "worker_alive": bool(self._worker.is_alive()),
            "shutdown": bool(self._shutdown_event.is_set()),
        }
        if self._ams_weight_tracker is not None:
            result["weight_demand"] = self._ams_weight_tracker.public_summary()
        return result

    def ams_weight_state_snapshot(self) -> Optional[Dict[str, Any]]:
        """CMM-private sparse-weight state; never consumed by GMM directly."""
        if self._ams_weight_tracker is None:
            return None
        return self._ams_weight_tracker.private_snapshot()

    def ams_weight_public_summary(self) -> Optional[Dict[str, Any]]:
        """Aggregate semantic demand safe to include in a lowered quote audit."""
        if self._ams_weight_tracker is None:
            return None
        return self._ams_weight_tracker.public_summary()

    def _scheduler_type_name(self) -> str:
        return type(self._scheduler).__name__

    def _scheduler_strategy_tag(self) -> str:
        return str(
            getattr(
                self._scheduler,
                "strategy_tag",
                self._scheduler_type_name(),
            )
        )

    def _scheduler_pending_snapshot(self) -> Dict[str, Any]:
        pending_by_session: Dict[str, int] = {}
        active_sessions = 0
        try:
            iterator = getattr(self._scheduler, "_iter_pending_requests", None)
            if callable(iterator):
                lock = getattr(self._scheduler, "_lock", None)
                cm = lock if lock is not None else nullcontext()
                with cm:
                    for req in iterator():
                        sid = req.session_id or f"src:{req.source_id}"
                        pending_by_session[str(sid)] = pending_by_session.get(str(sid), 0) + 1
        except Exception:
            pending_by_session = {}
        if pending_by_session:
            active_sessions = len(pending_by_session)
            pending = sum(pending_by_session.values())
        else:
            try:
                pending = int(self._scheduler.pending_count())
            except Exception:
                pending = 0
        return {
            "pending_at_step": int(pending),
            "active_sessions": int(active_sessions),
            "pending_by_session": pending_by_session,
        }

    def _pending_hint_pairs_for_swap(self, limit: int = 256) -> List[Tuple[Optional[str], List[int]]]:
        pairs: List[Tuple[Optional[str], List[int]]] = []
        try:
            iterator = getattr(self._scheduler, "_iter_pending_requests", None)
            if not callable(iterator):
                return pairs
            lock = getattr(self._scheduler, "_lock", None)
            cm = lock if lock is not None else nullcontext()
            with cm:
                for req in iterator():
                    hint = self._get_cluster_hint(req.id)
                    hint_list = self._hint_list_for_trace(hint)
                    if hint_list:
                        pairs.append((req.session_id or f"src:{req.source_id}", hint_list))
                    if len(pairs) >= int(limit):
                        break
        except Exception:
            return []
        return pairs

    @staticmethod
    def _hint_list_for_trace(hint: Any) -> List[int]:
        if hint is None:
            return []
        try:
            return [int(x) for x in hint if int(x) >= 0]
        except Exception:
            return []

    def _get_cluster_hint(self, request_id: str) -> Any:
        with self._cluster_hints_lock:
            return self._cluster_hints.get(request_id)

    def _get_cluster_hint_source(self, request_id: str) -> str:
        with self._cluster_hints_lock:
            return str(self._cluster_hint_sources.get(request_id, "missing"))

    def _set_cluster_hint(self, request_id: str, hint: Any, source: str) -> None:
        with self._cluster_hints_lock:
            self._cluster_hints[request_id] = hint
            self._cluster_hint_sources[request_id] = str(source or "unknown")

    def _pop_cluster_hint(self, request_id: str) -> None:
        with self._cluster_hints_lock:
            self._cluster_hints.pop(request_id, None)
            self._cluster_hint_sources.pop(request_id, None)
            self._hint_request_refs.pop(request_id, None)

    def _cluster_hints_snapshot(self) -> Dict[str, Any]:
        with self._cluster_hints_lock:
            return dict(self._cluster_hints)

    def _register_hint_request(self, request: SchedulerRequest) -> None:
        with self._cluster_hints_lock:
            self._hint_request_refs[request.id] = request

    def _hint_request_is_live(self, request: SchedulerRequest) -> bool:
        with self._cluster_hints_lock:
            return (
                self._hint_request_refs.get(request.id) is request
                and not request.future.done()
            )

    def _affinity_score_for_trace(
        self,
        req: SchedulerRequest,
        context: Optional[SchedulingContext],
    ) -> int:
        if context is None or context.gpu_resident_list_ids is None:
            return 0
        hints = context.cluster_hints or {}
        hint = self._hint_list_for_trace(hints.get(req.id))
        if not hint:
            return 0
        resident = context.gpu_resident_list_ids
        return sum(1 for lid in hint if lid in resident)

    def _attach_scheduler_trace(
        self,
        batch: List[SchedulerRequest],
        *,
        original_batch: List[SchedulerRequest],
        context: Optional[SchedulingContext],
        pending_snapshot: Dict[str, Any],
        context_build_us: int,
        should_step_us: int,
        step_us: int,
        before_dispatch_us: int,
    ) -> Dict[str, Any]:
        original_rank = {req.id: i for i, req in enumerate(original_batch)}
        batch_size = len(batch)
        hint_available = 0
        affinity_scores: List[int] = []
        dispatch_scores = {}
        score_snapshot = getattr(self._scheduler, "dispatch_score_snapshot", None)
        if callable(score_snapshot):
            try:
                dispatch_scores = score_snapshot()
            except Exception:
                dispatch_scores = {}
        session_counts: Dict[str, int] = {}
        for req in batch:
            sid = str(req.session_id or f"src:{req.source_id}")
            session_counts[sid] = session_counts.get(sid, 0) + 1
        now = time.monotonic()
        for rank, req in enumerate(batch):
            hint = (context.cluster_hints or {}).get(req.id) if context is not None else None
            hint_list = self._hint_list_for_trace(hint)
            hint_source = self._get_cluster_hint_source(req.id) if hint_list else "missing"
            affinity = self._affinity_score_for_trace(req, context)
            sid = str(req.session_id or f"src:{req.source_id}")
            with self._agent_turn_lock:
                turn_seq = int(self._request_turn_seq.get(req.id, 0) or 0)
            score_row = dict(dispatch_scores.get(req.id, {}) or {})
            if hint_list:
                hint_available += 1
            affinity_scores.append(int(affinity))
            timing = self._timing_registry.get(req)
            if timing is None:
                continue
            timing.scheduler_info = {
                "scheduler_type": self._scheduler_type_name(),
                "scheduler_strategy_tag": self._scheduler_strategy_tag(),
                "batch_size": int(batch_size),
                "batch_rank": int(rank),
                "pre_dispatch_rank": int(original_rank.get(req.id, rank)),
                "post_dispatch_rank": int(rank),
                "pending_at_step": int(pending_snapshot.get("pending_at_step", 0)),
                "active_sessions": int(pending_snapshot.get("active_sessions", 0)),
                "context_build_us": int(context_build_us),
                "should_step_us": int(should_step_us),
                "step_us": int(step_us),
                "before_dispatch_us": int(before_dispatch_us),
                "after_dispatch_us": 0,
                "session_id": req.session_id,
                "agent_session_id": sid,
                "turn_seq": int(turn_seq),
                "head_wait_us": int(max(0.0, now - req.enqueue_time) * 1_000_000),
                "in_flight": 0,
                "hint_available": bool(hint_list),
                "hint_nprobe": int(len(hint_list)),
                "scheduler_hint_available": bool(hint_list),
                "scheduler_hint_count": int(len(hint_list)),
                "hint_ready_before_step": bool(hint_list),
                "hint_source": str(hint_source),
                "actual_probe_count": 0,
                "affinity_score": int(affinity),
                "agent_locality_score": float(score_row.get("agent_locality_score", 0.0)),
                "batch_agent_group_size": int(score_row.get("batch_agent_group_size", session_counts.get(sid, 1)) or 0),
                "batch_probe_overlap": int(score_row.get("batch_probe_overlap", 0.0) or 0),
                "resident_affinity_score": int(score_row.get("resident_affinity_score", affinity) or 0),
                "fairness_score": float(score_row.get("fairness_score", 0.0)),
            }
        return {
            "event": "scheduler_batch",
            "scheduler_type": self._scheduler_type_name(),
            "scheduler_strategy_tag": self._scheduler_strategy_tag(),
            "batch_size": int(batch_size),
            "pending_at_step": int(pending_snapshot.get("pending_at_step", 0)),
            "active_sessions": int(pending_snapshot.get("active_sessions", 0)),
            "pending_by_session": dict(pending_snapshot.get("pending_by_session", {})),
            "context_build_us": int(context_build_us),
            "should_step_us": int(should_step_us),
            "step_us": int(step_us),
            "before_dispatch_us": int(before_dispatch_us),
            "after_dispatch_us": 0,
            "hint_available_count": int(hint_available),
            "affinity_score_sum": int(sum(affinity_scores)),
            "affinity_score_max": int(max(affinity_scores) if affinity_scores else 0),
            "agent_locality_score_sum": float(
                sum(float((dispatch_scores.get(req.id) or {}).get("agent_locality_score", 0.0)) for req in batch)
            ),
            "batch_probe_overlap_sum": int(
                sum(int((dispatch_scores.get(req.id) or {}).get("batch_probe_overlap", 0.0) or 0) for req in batch)
            ),
            "resident_affinity_score_sum": int(
                sum(int((dispatch_scores.get(req.id) or {}).get("resident_affinity_score", 0.0) or 0) for req in batch)
            ),
            "batch_agent_group_max": int(max(session_counts.values()) if session_counts else 0),
            "batch_trace_ids": [req.id for req in batch],
            "batch_session_ids": [req.session_id for req in batch],
        }

    def shutdown(self, drain: bool = True) -> None:
        self._shutdown_event.set()
        self._wake_event.set()
        self._hint_wake_event.set()
        if self._hint_worker.is_alive():
            self._hint_worker.join()
        self._worker.join()
        if drain:
            remaining = self._scheduler.flush()
            if remaining:
                self._process_batch(remaining)

    def submit(
        self,
        query: str,
        num: Optional[int],
        return_score: bool,
        source_id: str,
        session_id: Optional[str] = None,
    ) -> Future:
        if self._shutdown_event.is_set():
            raise AsyncShutdownError("async controller is shut down")
        if not isinstance(query, str) or not query:
            raise ValueError("query must be a non-empty string")
        if source_id is None or source_id == "":
            raise ValueError("source_id must be non-empty")

        if self._scheduler.pending_count() >= self._max_queue_size:
            raise EngineError("async queue is full")

        now = time.monotonic()
        request = SchedulerRequest(
            id=str(uuid.uuid4()),
            query=query,
            num=num,
            return_score=return_score,
            enqueue_time=now,
            source_id=source_id,
            future=Future(),
            session_id=session_id,
        )
        agent_key = str(session_id or f"src:{source_id}")
        with self._agent_turn_lock:
            turn_seq = int(self._agent_turn_seq.get(agent_key, 0)) + 1
            self._agent_turn_seq[agent_key] = turn_seq
            self._request_turn_seq[request.id] = turn_seq
        # Register timing sidecar immediately
        timing = RequestTiming(arrival_time=now, enqueue_time=now)
        self._timing_registry[request] = timing

        # NOTE: Track arrival for ServingInfo SHM.
        # Increment before publishing to the scheduler so a fast controller
        # cannot dequeue the request and flush a stale arrival counter.
        if self._serving_writer is not None and self._serving_scope == "pipeline":
            self._serving_writer.record_arrival()
        self._scheduler.add_request(request)
        self._register_hint_request(request)
        if self._hint_worker_enabled:
            self._hint_wake_event.set()
        self._wake_event.set()
        return request.future

    # NOTE: Build a cheap SchedulingContext snapshot from cached engine state.
    # Called before every should_step() to enable IVF-aware scheduling decisions.
    # All fields are optional; missing data degrades gracefully to FIFO behavior.
    def _build_context(self, now: float) -> SchedulingContext:
        gpu_resident = None
        cluster_stats = None
        engine = self._engine

        if (getattr(engine, '_gpu_eviction_supported', False)
                and hasattr(faiss, 'get_evicted_lists')
                and hasattr(getattr(engine, 'index', None), 'nlist')):
            try:
                evicted = frozenset(int(x) for x in faiss.get_evicted_lists(engine.index))
                nlist = int(engine.index.nlist)
                gpu_resident = frozenset(i for i in range(nlist) if i not in evicted)
            except Exception:
                pass

        if hasattr(engine, 'get_cluster_stats'):
            try:
                cluster_stats = engine.get_cluster_stats()
            except Exception:
                pass

        return SchedulingContext(
            now=now,
            gpu_resident_list_ids=gpu_resident,
            cluster_stats=cluster_stats,
            cluster_hints=self._cluster_hints_snapshot(),
        )

    def _resident_snapshot_for_trace(
        self,
        context: Optional[SchedulingContext],
    ) -> Tuple[Optional[FrozenSet[int]], int, int]:
        """Best-effort resident-list snapshot for request trace enrichment."""
        resident: Optional[FrozenSet[int]] = None
        if context is not None and context.gpu_resident_list_ids is not None:
            resident = context.gpu_resident_list_ids

        engine = self._engine
        index = getattr(engine, "index", None)
        nlist = 0
        try:
            nlist = int(getattr(index, "nlist", 0) or 0)
        except Exception:
            nlist = 0

        if (
            resident is None
            and getattr(engine, "_gpu_eviction_supported", False)
            and hasattr(faiss, "get_evicted_lists")
            and nlist > 0
        ):
            try:
                evicted = frozenset(int(x) for x in faiss.get_evicted_lists(index))
                resident = frozenset(i for i in range(nlist) if i not in evicted)
            except Exception:
                resident = None

        gpu_resident = len(resident) if resident is not None else 0
        cpu_cached = max(0, nlist - gpu_resident) if nlist > 0 and resident is not None else 0
        return resident, gpu_resident, cpu_cached

    def _pool_trace_snapshot(self) -> Tuple[int, int, int]:
        """Return aggregate pool total/free/used bytes, or zeros if unavailable."""
        total = 0
        free = 0
        resources = getattr(self._engine, "_gpu_resources", None) or []
        devices = getattr(self._engine, "_gpu_device_ids", None) or []
        for res, dev in zip(resources, devices):
            if res is None or not hasattr(res, "getPreallocPoolStatsForDevice"):
                continue
            try:
                stats = res.getPreallocPoolStatsForDevice(int(dev))
                total += int(getattr(stats, "totalBytes", 0) or 0)
                free += int(getattr(stats, "freeBytes", 0) or 0)
            except Exception:
                continue
        used = max(0, total - free)
        return total, free, used

    @staticmethod
    def _probe_trace_observation(
        hint: Any,
        resident: Optional[FrozenSet[int]],
    ) -> Tuple[List[int], int, int, int, float, str]:
        probed = [int(x) for x in hint] if hint is not None else []
        probed = [x for x in probed if x >= 0]
        probe_count = len(probed)
        if probe_count == 0:
            return probed, 0, 0, 0, 0.0, "empty"
        if resident is None:
            return probed, probe_count, 0, probe_count, 0.0, "cpu_only"
        gpu_probe_count = sum(1 for x in probed if x in resident)
        cpu_probe_count = max(0, probe_count - gpu_probe_count)
        gpu_fraction = gpu_probe_count / probe_count if probe_count else 0.0
        if gpu_probe_count == probe_count:
            path = "gpu_only"
        elif gpu_probe_count == 0:
            path = "cpu_only"
        else:
            path = "mixed"
        return probed, probe_count, gpu_probe_count, cpu_probe_count, gpu_fraction, path

    def _ensure_batch_probe_hints(
        self,
        requests: List[SchedulerRequest],
        embeddings: "np.ndarray",
    ) -> int:
        """Populate missing per-request IVF probe hints for trace coverage.

        Idle-window hint precompute is best effort and disappears under a
        saturated RPS workload. At this point the batch embeddings already
        exist, so one quantizer search gives request-level probe attribution
        without changing the HTTP API or search result path.
        """
        if self._trace_logger is None or not requests:
            return 0
        missing = [
            (i, req) for i, req in enumerate(requests)
            if self._get_cluster_hint(req.id) is None
        ]
        if not missing:
            return 0

        engine = self._engine
        index = getattr(engine, "index", None)
        quantizer = getattr(index, "quantizer", None)
        if index is None or quantizer is None or not hasattr(quantizer, "search"):
            return 0

        try:
            nprobe = int(getattr(index, "nprobe", 0) or 0)
        except Exception:
            nprobe = 0
        if nprobe <= 0:
            cfg = getattr(engine, "config", None)
            try:
                nprobe = int(getattr(cfg, "nprobe", 0) or 0)
            except Exception:
                nprobe = 0
        if nprobe <= 0:
            nprobe = int(self._hint_nprobe)
        try:
            nlist = int(getattr(index, "nlist", 0) or 0)
        except Exception:
            nlist = 0
        if nlist > 0:
            nprobe = min(nprobe, nlist)
        if nprobe <= 0:
            return 0

        try:
            row_ids = [i for i, _ in missing]
            batch_emb = embeddings[row_ids]
            _lock = getattr(self._engine, "_search_lock", None)
            _reader = getattr(_lock, "reader", None)
            _cm = _reader() if callable(_reader) else (_lock or nullcontext())
            # GPU quantizer.search uses the same StandardGpuResources temp
            # stack as index.search. Keep it under the search lock so the hint
            # path cannot interleave stack allocations with an in-flight search.
            with _cm:
                _, cluster_ids = quantizer.search(batch_emb, int(nprobe))
            filled = 0
            for (_, req), cids in zip(missing, cluster_ids):
                if self._get_cluster_hint(req.id) is None:
                    self._set_cluster_hint(req.id, cids, "late")
                    filled += 1
            return filled
        except Exception as exc:
            logger.debug("_ensure_batch_probe_hints failed: %s", exc)
            return 0

    def _trace_actual_probe_nprobe(self) -> int:
        """Return the full nprobe used for request-level probe accounting."""
        engine = self._engine
        index = getattr(engine, "index", None)
        nprobe = 0
        try:
            nprobe = int(getattr(index, "nprobe", 0) or 0)
        except Exception:
            nprobe = 0
        if nprobe <= 0:
            cfg = getattr(engine, "config", None)
            try:
                nprobe = int(getattr(cfg, "nprobe", 0) or 0)
            except Exception:
                nprobe = 0
        if nprobe <= 0:
            nprobe = int(self._hint_nprobe)
        try:
            nlist = int(getattr(index, "nlist", 0) or 0)
        except Exception:
            nlist = 0
        if nlist > 0:
            nprobe = min(nprobe, nlist)
        return max(0, int(nprobe))

    def _actual_probe_observations_for_trace(
        self,
        requests: List[SchedulerRequest],
        embeddings: "np.ndarray",
    ) -> Tuple[Dict[str, List[int]], Dict[str, Any]]:
        """Compute full-nprobe probe IDs for request trace attribution only.

        Scheduler hints may intentionally use fewer probes for cheap ordering.
        This helper keeps actual request hit-rate accounting tied to the full
        index nprobe without writing the result back into scheduler state.
        """
        meta: Dict[str, Any] = {
            "actual_probe_nprobe": 0,
            "scheduler_hint_nprobe": int(self._hint_nprobe),
            "actual_probe_observed_requests": 0,
            "actual_probe_reused_full_hints": 0,
            "actual_probe_quantizer_requests": 0,
        }
        if self._trace_logger is None or not requests:
            return {}, meta

        nprobe = self._trace_actual_probe_nprobe()
        meta["actual_probe_nprobe"] = int(nprobe)
        if nprobe <= 0:
            meta["actual_probe_observation_error"] = "invalid_nprobe"
            return {}, meta

        actual: Dict[str, List[int]] = {}
        missing_or_partial: List[Tuple[int, SchedulerRequest]] = []
        for i, req in enumerate(requests):
            hint_list = self._hint_list_for_trace(self._get_cluster_hint(req.id))
            if len(hint_list) == nprobe:
                actual[req.id] = hint_list
                meta["actual_probe_reused_full_hints"] += 1
            else:
                missing_or_partial.append((i, req))

        if missing_or_partial:
            engine = self._engine
            index = getattr(engine, "index", None)
            quantizer = getattr(index, "quantizer", None)
            if index is None or quantizer is None or not hasattr(quantizer, "search"):
                meta["actual_probe_observation_error"] = "missing_quantizer"
            else:
                try:
                    row_ids = [i for i, _ in missing_or_partial]
                    batch_emb = embeddings[row_ids]
                    _lock = getattr(engine, "_search_lock", None)
                    _reader = getattr(_lock, "reader", None)
                    _cm = _reader() if callable(_reader) else (_lock or nullcontext())
                    with _cm:
                        _, cluster_ids = quantizer.search(batch_emb, int(nprobe))
                    for (_, req), cids in zip(missing_or_partial, cluster_ids):
                        actual[req.id] = self._hint_list_for_trace(cids)
                    meta["actual_probe_quantizer_requests"] = len(missing_or_partial)
                except Exception as exc:
                    meta["actual_probe_observation_error"] = str(exc)

        meta["actual_probe_observed_requests"] = len(actual)
        return actual, meta

    def _loop(self) -> None:
        while not self._shutdown_event.is_set():
            now = time.monotonic()
            context_start = time.monotonic()
            context = self._build_context(now)
            context_build_us = int((time.monotonic() - context_start) * 1_000_000)
            pending_snapshot = self._scheduler_pending_snapshot()
            stable_swapper = getattr(self._engine, "_stable_swap_worker", None)
            if stable_swapper is not None:
                try:
                    stable_swapper.update_queued_demand(self._pending_hint_pairs_for_swap())
                except Exception:
                    pass
            should_start = time.monotonic()
            should_step = self._scheduler.should_step(now)
            should_step_us = int((time.monotonic() - should_start) * 1_000_000)
            if should_step:
                step_start = time.monotonic()
                batch = self._scheduler.step(now, context=context)
                step_us = int((time.monotonic() - step_start) * 1_000_000)
                if batch:
                    # NOTE: Apply before_dispatch hook (e.g., IvfAffinityScheduler
                    # reorders batch to maximize GPU cache hits).
                    original_batch = list(batch)
                    before_start = time.monotonic()
                    batch = self._scheduler.before_dispatch(batch, context)
                    before_dispatch_us = int(
                        (time.monotonic() - before_start) * 1_000_000
                    )
                    batch_profile = self._attach_scheduler_trace(
                        batch,
                        original_batch=original_batch,
                        context=context,
                        pending_snapshot=pending_snapshot,
                        context_build_us=context_build_us,
                        should_step_us=should_step_us,
                        step_us=step_us,
                        before_dispatch_us=before_dispatch_us,
                    )
                    # NOTE: Mark processing start time.
                    for req in batch:
                        timing = self._timing_registry.get(req)
                        if timing is not None:
                            timing.processing_start_time = time.monotonic()
                    # SHM publishing is owned by _ServingStatsWriter's publisher
                    # thread; the controller only updates intra-process accumulators.
                    self._add_processing_count(len(batch))
                    try:
                        self._process_batch(batch, context, profile_event=batch_profile)
                    finally:
                        self._add_processing_count(-len(batch))
                    after_start = time.monotonic()
                    self._scheduler.after_dispatch(batch, context)
                    after_dispatch_us = int(
                        (time.monotonic() - after_start) * 1_000_000
                    )
                    batch_profile["after_dispatch_us"] = int(after_dispatch_us)
                    for req in batch:
                        timing = self._timing_registry.get(req)
                        if timing is not None and timing.scheduler_info:
                            timing.scheduler_info["after_dispatch_us"] = int(after_dispatch_us)
                    # NOTE: Snapshot session priorities once per
                    # batch (cheap O(S)) for trace logging if scheduler exposes
                    # them. Non-session-aware schedulers leave this empty.
                    priority_snapshot: Dict[str, float] = {}
                    if (
                        self._trace_logger is not None
                        and hasattr(self._scheduler, "session_priority_snapshot")
                    ):
                        try:
                            priority_snapshot = self._scheduler.session_priority_snapshot()
                        except Exception:
                            priority_snapshot = {}
                    # NOTE: Mark feedback end and record trace.
                    for req in batch:
                        timing = self._timing_registry.get(req)
                        if timing is not None:
                            timing.feedback_end_time = time.monotonic()
                            if self._trace_logger is not None:
                                sp = None
                                if priority_snapshot:
                                    sid = req.session_id
                                    key = (
                                        f"sid:{sid}"
                                        if sid
                                        else f"src:{req.source_id}"
                                    )
                                    sp = priority_snapshot.get(key)
                                # NOTE: B4: pull per-request
                                # enrichment populated by _process_batch (B5).
                                # Missing key -> None -> INV-ENR-4 baseline.
                                enrichment = self._per_request_enrichments.pop(
                                    req.id, None
                                )
                                self._trace_logger.record(
                                    timing, req,
                                    session_priority=sp,
                                    enrichment=enrichment,
                                )
                            # Clean up sidecar to prevent unbounded growth
                            self._timing_registry.pop(req, None)
                            with self._agent_turn_lock:
                                self._request_turn_seq.pop(req.id, None)
                    if self._schedule_logger is not None:
                        self._schedule_logger.record(batch_profile)
                    continue
            # NOTE: Idle window: precompute cluster hints for pending requests.
            self._maybe_precompute_hints()
            self._wake_event.wait(timeout=self._idle_sleep_s)
            self._wake_event.clear()

    def _hint_worker_loop(self) -> None:
        if not self._hint_worker_enabled:
            return
        while not self._shutdown_event.is_set():
            self._hint_wake_event.wait(timeout=self._idle_sleep_s)
            self._hint_wake_event.clear()
            while not self._shutdown_event.is_set():
                filled = self._precompute_pending_hints(
                    source="worker",
                    event_name="scheduler_hint_worker_batch",
                    skip_event_name="scheduler_hint_worker_skip",
                )
                if filled <= 0:
                    break

    # NOTE: Precompute cluster hints for pending requests. The
    # background worker calls this eagerly after enqueue; the controller loop
    # also calls it during idle windows as a harmless fallback. It only runs
    # encoder + serialized quantizer.search and never loads/evicts IVF lists.
    def _precompute_pending_hints(
        self,
        *,
        source: str,
        event_name: str,
        skip_event_name: str = "scheduler_hint_precompute_skip",
    ) -> int:
        engine = self._engine
        if not hasattr(engine, 'encoder'):
            return 0
        index = getattr(engine, 'index', None)
        if index is None or not hasattr(index, 'quantizer') or not hasattr(index, 'nprobe'):
            return 0

        pending = self._scheduler.peek_unhinted_requests(
            self._cluster_hints_snapshot(), limit=self._max_hint_batch
        )
        if not pending:
            return 0
        if bool(getattr(engine, "_infuma_budget_maintenance_active", False)):
            if self._schedule_logger is not None:
                self._schedule_logger.record({
                    "event": skip_event_name,
                    "scheduler_type": self._scheduler_type_name(),
                    "reason": "budget_maintenance_active",
                    "pending_requests": len(pending),
                    "source": str(source),
                })
            return 0
        live_pending = [
            req for req in pending
            if self._hint_request_is_live(req) and self._get_cluster_hint(req.id) is None
        ]
        if not live_pending:
            if self._schedule_logger is not None:
                self._schedule_logger.record({
                    "event": skip_event_name,
                    "scheduler_type": self._scheduler_type_name(),
                    "reason": "no_live_unhinted_requests",
                    "pending_requests": len(pending),
                    "source": str(source),
                })
            return 0
        profile_event: Optional[Dict[str, Any]] = None
        if self._schedule_logger is not None:
            profile_event = {
                "event": event_name,
                "scheduler_type": self._scheduler_type_name(),
                "scheduler_strategy_tag": self._scheduler_strategy_tag(),
                "pending_requests": len(live_pending),
                "hint_nprobe": int(self._hint_nprobe),
                "source": str(source),
            }
            _profile_t0 = time.monotonic()
            _encode_us = 0
            _quantizer_us = 0
        try:
            encode_start = time.monotonic()
            with self._encoder_lock:
                emb = engine.encoder.encode([r.query for r in live_pending])
            encode_done = time.monotonic()
            quantizer_start = encode_done
            _lock = getattr(engine, "_search_lock", None)
            _reader = getattr(_lock, "reader", None)
            _cm = _reader() if callable(_reader) else (_lock or nullcontext())
            quantizer_lock_start = time.monotonic()
            # The hint worker is request-adjacent, but quantizer.search is a
            # real Faiss GPU call. Serialize it with index.search to preserve
            # StandardGpuResources' LIFO temporary-memory contract.
            with _cm:
                quantizer_lock_acquired = time.monotonic()
                _, cluster_ids = index.quantizer.search(emb, self._hint_nprobe)
            quantizer_done = time.monotonic()
            if profile_event is not None:
                _encode_us = int((encode_done - encode_start) * 1_000_000)
                _quantizer_lock_wait_us = int(
                    (quantizer_lock_acquired - quantizer_lock_start) * 1_000_000
                )
                _quantizer_us = int((quantizer_done - quantizer_start) * 1_000_000)
            filled = 0
            skipped_dispatched = 0
            skipped_existing = 0
            now = time.monotonic()
            max_age_us = 0
            for req, cids in zip(live_pending, cluster_ids):
                max_age_us = max(
                    max_age_us,
                    int(max(0.0, now - req.enqueue_time) * 1_000_000),
                )
                if not self._hint_request_is_live(req):
                    skipped_dispatched += 1
                    continue
                if self._get_cluster_hint(req.id) is not None:
                    skipped_existing += 1
                    continue
                self._set_cluster_hint(req.id, cids, source)
                filled += 1
        except Exception as exc:
            if self._schedule_logger is not None:
                self._schedule_logger.record({
                    "event": skip_event_name,
                    "scheduler_type": self._scheduler_type_name(),
                    "reason": "exception",
                    "error": str(exc),
                    "pending_requests": len(live_pending),
                    "source": str(source),
                })
            return 0
        if profile_event is not None:
            profile_event["filled"] = int(filled)
            profile_event["skipped_dispatched"] = int(skipped_dispatched)
            profile_event["skipped_existing"] = int(skipped_existing)
            profile_event["max_queue_age_us"] = int(max_age_us)
            profile_event["encode_us"] = int(_encode_us)
            profile_event["quantizer_us"] = int(_quantizer_us)
            profile_event["quantizer_lock_wait_us"] = int(
                locals().get("_quantizer_lock_wait_us", 0)
            )
            profile_event["total_us"] = int((time.monotonic() - _profile_t0) * 1_000_000)
            profile_event["precompute_ms"] = (time.monotonic() - _profile_t0) * 1000.0
            self._schedule_logger.record(profile_event)
        return int(filled)

    # NOTE: Idle fallback for hint precompute. The eager background
    # worker is the primary path; this keeps old low-load behavior intact.
    def _maybe_precompute_hints(self) -> None:
        if not self._hint_worker_enabled:
            return
        self._precompute_pending_hints(
            source="idle",
            event_name="scheduler_hint_precompute",
            skip_event_name="scheduler_hint_precompute_skip",
        )

    def _process_batch(
        self,
        batch: List[SchedulerRequest],
        context=None,
        profile_event: Optional[Dict[str, Any]] = None,
    ) -> None:
        if not batch:
            return
        # NOTE: Measure batch processing time for ServingInfo.
        _t0 = time.monotonic()

        grouped: Dict[tuple, List[SchedulerRequest]] = defaultdict(list)
        for request in batch:
            grouped[(request.num, request.return_score)].append(request)

        for (num, return_score), requests in grouped.items():
            queries = [req.query for req in requests]
            # NOTE: Encode outside the search lock: CPU-bound work that
            # can overlap with GPU operations from other threads.
            group_start = time.monotonic()
            encode_start = group_start
            try:
                with self._encoder_lock:
                    encode_kwargs = {}
                    if getattr(self._engine.encoder, "_remote", None) is not None:
                        encode_kwargs = {
                            "ams_root_ids": [
                                str(req.session_id or f"src:{req.source_id}")
                                for req in requests
                            ],
                            "ams_call_ids": [f"embed:{req.id}" for req in requests],
                        }
                    embeddings = self._engine.encoder.encode(queries, **encode_kwargs)
            except Exception as exc:
                encode_done = time.monotonic()
                for req in requests:
                    if not req.future.done():
                        req.future.set_exception(exc)
                    self._pop_cluster_hint(req.id)
                    timing = self._timing_registry.get(req)
                    if timing is not None:
                        timing.batch_size = len(requests)
                        timing.batch_encode_us = int(
                            (encode_done - encode_start) * 1_000_000
                        )
                        timing.batch_total_us = int(
                            (encode_done - group_start) * 1_000_000
                        )
                        timing.processing_end_time = encode_done
                continue
            encode_done = time.monotonic()
            index_stage_started = encode_done
            if self._serving_writer is not None and self._serving_scope == "index":
                self._serving_writer.record_arrival(len(requests))
            if profile_event is not None:
                profile_event["group_count"] = int(profile_event.get("group_count", 0)) + 1
                profile_event["encode_us"] = int(profile_event.get("encode_us", 0)) + int(
                    (encode_done - encode_start) * 1_000_000
                )

            # NOTE: B5: open a batch-level enrichment context so
            # gpu_wrappers swap events fired during _batch_search_preencoded
            # accumulate under one batch_id. We split the batch summary across
            # requests by uniform attribution after the search returns; per-
            # request probed_list_ids come from a full-nprobe trace-only
            # quantizer observation, while scheduler hints remain a separate
            # lower-cost signal for ordering.
            buf = getattr(self._engine, "_enrichment_buffer", None)
            batch_id: Optional[str] = None
            batch_token = None
            if buf is not None:
                try:
                    batch_id = f"batch:{requests[0].id}"
                    batch_token = buf.begin(batch_id)
                except Exception:
                    buf = None  # disable enrichment for this batch
                    batch_id = None
                    batch_token = None

            try:
                hint_fill_start = time.monotonic()
                hints_filled = self._ensure_batch_probe_hints(requests, embeddings)
                hint_fill_us = int((time.monotonic() - hint_fill_start) * 1_000_000)
                if profile_event is not None:
                    profile_event["hint_fill_us"] = int(
                        profile_event.get("hint_fill_us", 0)
                    ) + hint_fill_us
                    profile_event["hints_filled"] = int(
                        profile_event.get("hints_filled", 0)
                    ) + int(hints_filled)
                actual_probe_start = time.monotonic()
                actual_probe_by_req, actual_probe_meta = (
                    self._actual_probe_observations_for_trace(requests, embeddings)
                )
                actual_probe_us = int(
                    (time.monotonic() - actual_probe_start) * 1_000_000
                )
                if profile_event is not None:
                    profile_event["actual_probe_observation_us"] = int(
                        profile_event.get("actual_probe_observation_us", 0)
                    ) + actual_probe_us
                    for key, value in actual_probe_meta.items():
                        if isinstance(value, (int, float)):
                            if key.endswith("_nprobe"):
                                profile_event[key] = int(value)
                            else:
                                profile_event[key] = int(profile_event.get(key, 0)) + int(value)
                        elif value:
                            profile_event[key] = value
                for _req in requests:
                    _timing = self._timing_registry.get(_req)
                    if _timing is not None and _timing.scheduler_info is not None:
                        _actual_list = actual_probe_by_req.get(
                            _req.id,
                            self._hint_list_for_trace(self._get_cluster_hint(_req.id)),
                        )
                        _timing.scheduler_info["actual_probe_count"] = int(
                            len(_actual_list)
                        )
                        _timing.scheduler_info["late_hints_filled"] = bool(
                            self._get_cluster_hint_source(_req.id) == "late"
                        )
                stable_swapper = getattr(self._engine, "_stable_swap_worker", None)
                if stable_swapper is not None:
                    try:
                        stable_swapper.record_probe_observations(
                            (
                                (req.session_id or f"src:{req.source_id}", actual_probe_by_req.get(req.id, []))
                                for req in requests
                            )
                        )
                    except Exception:
                        pass
                    actual_probe_union = set()
                    for _probes in actual_probe_by_req.values():
                        try:
                            actual_probe_union.update(int(x) for x in _probes if int(x) >= 0)
                        except Exception:
                            pass
                    try:
                        pending_count = int(self._scheduler.pending_count())
                    except Exception:
                        pending_count = 0
                    try:
                        bootstrap_start = time.monotonic()
                        stable_swapper.try_bootstrap_before_search(
                            batch_size=len(requests),
                            pending_count=pending_count,
                            queue_depth=pending_count,
                            protected_probe_ids=actual_probe_union,
                        )
                        if profile_event is not None:
                            profile_event["stable_swap_bootstrap_us"] = int(
                                profile_event.get("stable_swap_bootstrap_us", 0)
                            ) + int((time.monotonic() - bootstrap_start) * 1_000_000)
                    except Exception:
                        pass
                # (D) INV-LO-1: async controller invokes _batch_search_preencoded
                # which is a reader path (search-only).
                # (T-1) INV-TLS-1,2 + INV-INFLIGHT-1: mark the reader context
                # and freeze the current batch's probe IDs so the eviction
                # callback (if triggered via auto_fetch alloc) can protect them.
                batch_probe_union: set = set()
                for _req in requests:
                    _h = self._get_cluster_hint(_req.id)
                    if _h is not None:
                        try:
                            batch_probe_union.update(int(x) for x in _h if int(x) >= 0)
                        except Exception:
                            pass
                search_lock_wait_start = time.monotonic()
                _lock = self._engine._search_lock
                _reader = getattr(_lock, "reader", None)
                _cm = _reader() if callable(_reader) else _lock
                with _cm:
                    search_lock_acquired = time.monotonic()
                    _enter_search_reader(self._engine, probe_ids=batch_probe_union)
                    active_weight_calls = []
                    try:
                        if self._ams_weight_tracker is not None:
                            for req in requests:
                                root_id = str(
                                    req.session_id or f"src:{req.source_id}"
                                )
                                call_id = f"index:{req.id}"
                                self._ams_weight_tracker.enter(
                                    root_id=root_id,
                                    call_id=call_id,
                                    unit_ids=actual_probe_by_req.get(req.id, ()),
                                )
                                active_weight_calls.append((root_id, call_id))
                        search_start = time.monotonic()
                        result = self._engine._batch_search_preencoded(
                            embeddings=embeddings,
                            query_id_list=requests,
                            num=num,
                            return_score=return_score,
                        )
                        search_done = time.monotonic()
                    finally:
                        for root_id, call_id in reversed(active_weight_calls):
                            self._ams_weight_tracker.exit(
                                root_id=root_id, call_id=call_id
                            )
                        _exit_search_reader()
                search_lock_wait_us = int(
                    (search_lock_acquired - search_lock_wait_start) * 1_000_000
                )
                search_us = int((search_done - search_start) * 1_000_000)
                if profile_event is not None:
                    profile_event["search_lock_wait_us"] = int(
                        profile_event.get("search_lock_wait_us", 0)
                    ) + search_lock_wait_us
                    profile_event["search_us"] = int(
                        profile_event.get("search_us", 0)
                    ) + search_us
                postprocess_start = search_done
                # (T-3) INV-DEFER-2: after releasing reader, drain any shrink
                # that was deferred during this batch. Best-effort: failure
                # here does not affect search result.
                try:
                    self._engine._drain_pending_shrink()
                except Exception as _drain_exc:
                    logger.debug("_drain_pending_shrink failed: %s", _drain_exc)
                # NOTE: B5: end the batch-level context AS SOON AS
                # the search returns so the summary captures only this batch's
                # swap events.
                batch_summary = None
                if buf is not None:
                    try:
                        batch_summary = buf.end(batch_id, batch_token)
                    except Exception:
                        batch_summary = None
                    batch_token = None  # consumed; do not double-end in finally
                # NOTE: Phase 2: feed per-session cluster hits into
                # the SessionClusterFootprint before clearing the hint cache.
                # Hints are the quantizer.search estimate (not actual probed
                # lists); accurate enough for the protect_set heuristic and
                # zero extra GPU work.
                footprint = getattr(self._engine, "_session_footprint", None)
                # NOTE: Session-Aware V3 / A1: feed the SAME hint
                # signal into GlobalClusterPopularity when A1 is enabled.
                # Consuming the same signal guarantees footprint.protect_set
                # and global_popularity.hot_set are coherent. V3 / A6:
                # similarly feed SessionClusterRegistry.
                global_pop = getattr(self._engine, "_global_popularity", None)
                cluster_reg = getattr(self._engine, "_session_cluster_registry", None)
                if footprint is not None or global_pop is not None or cluster_reg is not None:
                    fnow = time.monotonic()
                    for req in requests:
                        sid = req.session_id
                        hint = self._get_cluster_hint(req.id)
                        if hint is None:
                            continue
                        # A1 is session-agnostic — record regardless of sid.
                        if global_pop is not None:
                            try:
                                global_pop.record(hint)
                            except Exception:
                                pass
                        if not sid:
                            continue
                        if footprint is not None:
                            try:
                                footprint.record_batch(sid, hint, fnow)
                            except Exception:
                                pass
                        # A6: session-cluster assignment + group footprint merge.
                        # assign() is idempotent; safe to call every request.
                        if cluster_reg is not None:
                            try:
                                probe_set = set(int(x) for x in hint if int(x) >= 0)
                                cluster_reg.assign(sid, probe_set)
                                cluster_reg.update_group_footprint(sid, list(probe_set))
                            except Exception:
                                pass
                # NOTE: B5: build per-request enrichment objects
                # from (actual_probe_by_req[req.id], batch_summary). This must happen
                # BEFORE the cluster-hint pop below. Uniform-divide swap bytes
                # across batch members; loaded_list_ids / evicted_list_ids are
                # batch-level and shared across requests (M4/E3 analyses divide
                # if needed). turn_id is left None until SchedulerRequest grows
                # the field.
                if batch_summary is not None:
                    from .request_enrichment import RequestEnrichment as _Enrich
                    n = max(1, len(requests))
                    resident_lists, batch_gpu_lists, batch_cpu_lists = (
                        self._resident_snapshot_for_trace(context)
                    )
                    pool_total, pool_free, pool_used = self._pool_trace_snapshot()
                    hit_observations: List[Tuple[int, int]] = []
                    for req in requests:
                        try:
                            actual_probe = actual_probe_by_req.get(
                                req.id,
                                self._hint_list_for_trace(self._get_cluster_hint(req.id)),
                            )
                            scheduler_info = (
                                self._timing_registry.get(req).scheduler_info
                                if self._timing_registry.get(req) is not None
                                else {}
                            )
                            (
                                probed,
                                probe_count,
                                gpu_probe_count,
                                cpu_probe_count,
                                gpu_probe_fraction,
                                search_path,
                            ) = self._probe_trace_observation(actual_probe, resident_lists)
                            (
                                source_counts,
                                source_fractions,
                            ) = self._engine._gpu_probe_sources(
                                probed, resident_lists
                            )
                            (
                                intra_gpu,
                                inter_gpu,
                                cold_gpu,
                            ) = self._engine._probe_reuse_counts(
                                req.session_id, probed, resident_lists
                            )
                            hit_observations.append((probe_count, gpu_probe_count))
                            self._per_request_enrichments[req.id] = _Enrich(
                                request_id=req.id,
                                session_id=req.session_id,
                                turn_id=None,
                                probed_list_ids=probed,
                                contributing_list_ids=[],
                                loaded_list_ids=list(batch_summary.loaded_list_ids),
                                evicted_list_ids=list(batch_summary.evicted_list_ids),
                                h2d_bytes=batch_summary.h2d_bytes // n,
                                d2h_bytes=batch_summary.d2h_bytes // n,
                                budget_available_bytes=batch_summary.budget_available_bytes,
                                retrieval_gpu_used_bytes=batch_summary.retrieval_gpu_used_bytes,
                                llm_kv_used_bytes=batch_summary.llm_kv_used_bytes,
                                probe_count=probe_count,
                                gpu_probe_count=gpu_probe_count,
                                cpu_fallback_probe_count=cpu_probe_count,
                                gpu_probe_fraction=gpu_probe_fraction,
                                search_path=search_path,
                                batch_gpu_resident_lists=batch_gpu_lists,
                                batch_cpu_cached_lists=batch_cpu_lists,
                                pool_total_bytes=pool_total,
                                pool_free_bytes=pool_free,
                                pool_used_bytes=pool_used,
                                gpu_probe_count_by_source=source_counts,
                                gpu_probe_fraction_by_source=source_fractions,
                                intra_session_gpu_probe_count=intra_gpu,
                                inter_session_gpu_probe_count=inter_gpu,
                                cold_gpu_probe_count=cold_gpu,
                                actual_probe_count=probe_count,
                                scheduler_hint_available=bool(
                                    scheduler_info.get("scheduler_hint_available", False)
                                ),
                                scheduler_hint_count=int(
                                    scheduler_info.get("scheduler_hint_count", 0) or 0
                                ),
                                hint_ready_before_step=bool(
                                    scheduler_info.get("hint_ready_before_step", False)
                                ),
                                hint_source=str(self._get_cluster_hint_source(req.id)),
                            )
                        except Exception:
                            pass
                    stable_swapper = getattr(self._engine, "_stable_swap_worker", None)
                    if stable_swapper is not None and hit_observations:
                        try:
                            stable_swapper.record_hit_observations(hit_observations)
                        except Exception:
                            pass
                    for req in requests:
                        probed = actual_probe_by_req.get(
                            req.id,
                            self._hint_list_for_trace(self._get_cluster_hint(req.id)),
                        )
                        self._engine._record_probe_history(req.session_id, probed)
                # Clean up consumed cluster hints to avoid unbounded growth.
                for req in requests:
                    self._pop_cluster_hint(req.id)

                if return_score:
                    results, scores = result
                    if len(results) != len(requests) or len(scores) != len(requests):
                        raise EngineError("batch search returned mismatched result sizes")
                    for req, res, score in zip(requests, results, scores):
                        if not req.future.done():
                            req.future.set_result((res, score))
                else:
                    results = result
                    if len(results) != len(requests):
                        raise EngineError("batch search returned mismatched result sizes")
                    for req, res in zip(requests, results):
                        if not req.future.done():
                            req.future.set_result(res)
                stable_swapper = getattr(self._engine, "_stable_swap_worker", None)
                if stable_swapper is not None:
                    try:
                        pending_count = int(self._scheduler.pending_count())
                    except Exception:
                        pending_count = 0
                    try:
                        stable_swapper.notify_window(
                            batch_size=len(requests),
                            pending_count=pending_count,
                            queue_depth=pending_count,
                            search_us=search_us,
                        )
                    except Exception:
                        pass
                # NOTE: Mark processing end time.
                postprocess_done = time.monotonic()
                postprocess_us = int(
                    (postprocess_done - postprocess_start) * 1_000_000
                )
                group_total_us = int((postprocess_done - group_start) * 1_000_000)
                if profile_event is not None:
                    profile_event["postprocess_us"] = int(
                        profile_event.get("postprocess_us", 0)
                    ) + postprocess_us
                    profile_event["total_us"] = int(
                        profile_event.get("total_us", 0)
                    ) + group_total_us
                encode_us = int((encode_done - encode_start) * 1_000_000)
                for req in requests:
                    timing = self._timing_registry.get(req)
                    if timing is not None:
                        timing.batch_size = len(requests)
                        timing.batch_encode_us = encode_us
                        timing.batch_search_lock_wait_us = search_lock_wait_us
                        timing.batch_search_us = search_us
                        timing.batch_postprocess_us = postprocess_us
                        timing.batch_total_us = group_total_us
                        timing.processing_end_time = postprocess_done
            except Exception as exc:
                failure_done = time.monotonic()
                encode_us = int((encode_done - encode_start) * 1_000_000)
                group_total_us = int((failure_done - group_start) * 1_000_000)
                for req in requests:
                    if not req.future.done():
                        req.future.set_exception(exc)
                    self._pop_cluster_hint(req.id)
                    timing = self._timing_registry.get(req)
                    if timing is not None:
                        timing.batch_size = len(requests)
                        timing.batch_encode_us = encode_us
                        timing.batch_total_us = group_total_us
                        timing.processing_end_time = failure_done
            finally:
                # NOTE: B5: defensive cleanup if begin() succeeded
                # but end() never ran (exception thrown before the eager end()
                # above). Idempotent: end() returns None for unknown ids.
                if buf is not None and batch_token is not None:
                    try:
                        buf.end(batch_id, batch_token)
                    except Exception:
                        pass
                if (
                    self._serving_writer is not None
                    and self._serving_scope == "index"
                ):
                    self._serving_writer.record_completion(
                        len(requests),
                        int((time.monotonic() - index_stage_started) * 1_000_000),
                    )

        # NOTE: Record batch completion for ServingInfo SHM.
        if self._serving_writer is not None and self._serving_scope == "pipeline":
            _elapsed_us = int((time.monotonic() - _t0) * 1_000_000)
            self._serving_writer.record_completion(len(batch), _elapsed_us)


class _StableSwapWorker:
    """Experimental stable-budget hot/cold IVF list swapper.

    The worker is intentionally conservative: request threads only feed probe
    observations or notify batch-tail windows. Planning and residency mutation
    stay on the background thread, and mutation still requires the engine
    search writer lock.
    """

    _MIN_SIZE_BYTES = 1024 * 1024
    _HOT_WAKE_THRESHOLD = 64
    _MAX_NO_BENEFIT_BACKOFF_S = 8.0
    _MAX_SEARCH_BUSY_BACKOFF_S = 4.0
    _IDLE_FALLBACK_MIN_S = 5.0
    _WINDOW_WRITER_TIMEOUT_S = 0.02
    _RECENT_PROBE_WINDOW = 512
    _INTRA_SESSION_WINDOW = 32
    _DEFAULT_LOAD_MS_PER_MB = 0.75
    _DEFAULT_EVICT_MS_PER_MB = 0.20
    _COST_EWMA_ALPHA = 0.2

    def __init__(self, engine: "FaissEngine", config: FaissEnginConfig):
        self._engine = engine
        self._interval_s = max(
            0.05, float(getattr(config, "stable_swap_interval_ms", 1000)) / 1000.0
        )
        self._max_bytes = max(
            0, int(getattr(config, "stable_swap_max_bytes_per_round", 256 * 1024 * 1024) or 0)
        )
        self._max_lists = max(
            0, int(getattr(config, "stable_swap_max_lists_per_round", 16) or 0)
        )
        self._min_gain = float(getattr(config, "stable_swap_min_score_gain", 1.0) or 0.0)
        self._cooldown_s = max(
            0.0, float(getattr(config, "stable_swap_cooldown_ms", 20000)) / 1000.0
        )
        self._policy = str(getattr(config, "stable_swap_policy", "latency_gain_v1"))
        self._saved_ms_per_probe = max(
            0.0, float(getattr(config, "stable_swap_saved_ms_per_probe", 10.0) or 0.0)
        )
        self._min_benefit_cost_ratio = max(
            0.0, float(getattr(config, "stable_swap_min_benefit_cost_ratio", 2.0) or 0.0)
        )
        self._min_net_gain_ms = max(
            0.0, float(getattr(config, "stable_swap_min_net_gain_ms", 100.0) or 0.0)
        )
        self._execute_budget_ms = max(
            0.0, float(getattr(config, "stable_swap_execute_budget_ms", 50.0) or 0.0)
        )
        self._evict_required_enabled = bool(
            getattr(config, "stable_swap_evict_required_enabled", False)
        )
        self._min_evict_fill_ratio = max(
            0.0, float(getattr(config, "stable_swap_min_evict_fill_ratio", 0.9) or 0.0)
        )
        self._min_loaded_to_evicted_ratio = max(
            0.0,
            float(getattr(config, "stable_swap_min_loaded_to_evicted_ratio", 0.7) or 0.0),
        )
        self._max_evict_lists = max(
            0, int(getattr(config, "stable_swap_max_evict_lists_per_round", 2) or 0)
        )
        self._max_bytes_per_minute = max(
            0,
            int(getattr(config, "stable_swap_max_bytes_per_minute", 512 * 1024 * 1024) or 0),
        )
        self._max_rounds_per_minute = max(
            0, int(getattr(config, "stable_swap_max_rounds_per_minute", 4) or 0)
        )
        self._protect_s = max(
            0.0, float(getattr(config, "stable_swap_protect_ms", 30000)) / 1000.0
        )
        self._hot_candidate_k = max(
            1, int(getattr(config, "stable_swap_hot_candidate_k", 64) or 64)
        )
        self._cold_candidate_k = max(
            1, int(getattr(config, "stable_swap_cold_candidate_k", 32) or 32)
        )
        self._candidate_pool_limit = max(
            self._hot_candidate_k * 2,
            self._cold_candidate_k * 2,
            self._hot_candidate_k + self._cold_candidate_k,
        )
        self._min_plan_interval_s = max(
            0.0, float(getattr(config, "stable_swap_min_plan_interval_ms", 500)) / 1000.0
        )
        self._bootstrap_enabled = bool(
            getattr(config, "stable_swap_bootstrap_enabled", False)
        )
        self._bootstrap_duration_s = max(
            0.0, float(getattr(config, "stable_swap_bootstrap_duration_s", 30.0) or 0.0)
        )
        self._bootstrap_max_batches = max(
            0, int(getattr(config, "stable_swap_bootstrap_max_batches", 8) or 0)
        )
        self._bootstrap_max_bytes_total = max(
            0,
            int(
                getattr(
                    config,
                    "stable_swap_bootstrap_max_bytes_total",
                    512 * 1024 * 1024,
                )
                or 0
            ),
        )
        self._bootstrap_max_bytes_per_round = max(
            0,
            int(
                getattr(
                    config,
                    "stable_swap_bootstrap_max_bytes_per_round",
                    128 * 1024 * 1024,
                )
                or 0
            ),
        )
        self._bootstrap_max_lists_per_round = max(
            0,
            int(getattr(config, "stable_swap_bootstrap_max_lists_per_round", 8) or 0),
        )
        self._bootstrap_queue_factor = max(
            0.0,
            float(getattr(config, "stable_swap_bootstrap_queue_factor", 4.0) or 0.0),
        )
        self._hit_gate_enabled = bool(getattr(config, "stable_swap_hit_gate_enabled", True))
        self._hit_gate_pause_ratio = max(
            0.0, float(getattr(config, "stable_swap_hit_gate_pause_ratio", 0.90) or 0.0)
        )
        self._hit_gate_resume_ratio = max(
            0.0, float(getattr(config, "stable_swap_hit_gate_resume_ratio", 0.80) or 0.0)
        )
        self._hit_gate_window_requests = max(
            1,
            int(getattr(config, "stable_swap_hit_gate_window_requests", 128) or 128),
        )
        self._profile_oracle_fraction = self._load_profile_oracle_fraction(config)
        self._hit_gate_paused = False
        self._hit_window = deque()
        self._hit_window_requests = 0
        self._hit_window_probes = 0
        self._hit_window_hits = 0
        self._bootstrap_start_ts = time.monotonic()
        self._bootstrap_batches = 0
        self._bootstrap_migrated_bytes = 0
        self._max_batch_size = max(1, int(getattr(config, "retrieval_batch_size", 1) or 1))
        try:
            self._max_batch_size = max(
                self._max_batch_size,
                int(getattr(config, "dynamic_max_batch_size", 0) or 0),
                int(getattr(config, "async_max_batch_size", 0) or 0),
            )
        except Exception:
            pass
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._loop, daemon=True)

        self._cache_lock = threading.RLock()
        self._list_gpu_bytes: List[int] = []
        self._resident: set = set()
        self._evicted: set = set()
        self._pinned_ids: set = set()
        self._cache_ready = False
        self._cache_version = 0
        self._last_plan_cache_version = 0

        self._probe_seq = 0
        self._probe_count: Dict[int, int] = {}
        self._last_probe_seq: Dict[int, int] = {}
        self._last_probe_time: Dict[int, float] = {}
        self._list_agent_sessions: Dict[int, set] = {}
        self._last_session_probe_seq: Dict[Tuple[str, int], int] = {}
        self._intra_session_recent_hits: Dict[int, int] = {}
        self._queued_demand: Dict[int, int] = {}
        self._hot_pool: Dict[int, Dict[str, Any]] = {}
        self._cold_pool: Dict[int, Dict[str, Any]] = {}
        self._new_hot_probes_since_plan = 0

        self._last_swap_ts: Dict[int, float] = {}
        self._last_loaded_ts: Dict[int, float] = {}
        self._last_evicted_ts: Dict[int, float] = {}
        self._zero_byte_evict_ts: Dict[int, float] = {}
        self._zero_byte_load_ts: Dict[int, float] = {}
        self._load_error_ts: Dict[int, float] = {}
        self._migration_history = deque()
        self._load_ms_per_mb = self._DEFAULT_LOAD_MS_PER_MB
        self._evict_ms_per_mb = self._DEFAULT_EVICT_MS_PER_MB

        self._no_benefit_streak = 0
        self._search_busy_streak = 0
        self._next_plan_time = 0.0
        self._last_plan_attempt_ts = 0.0
        self._last_queued_demand_signature: Optional[Tuple[Tuple[int, int], ...]] = None

        self._window_event = threading.Event()
        self._window_lock = threading.Lock()
        self._pending_window: Optional[Dict[str, Any]] = None
        self._pending_window_count = 0
        self._plan_lock = threading.Lock()
        self._pending_plan: Optional[Dict[str, Any]] = None
        self._plan_id = 0
        self._planner_requested = False

    def _load_profile_oracle_fraction(self, config: FaissEnginConfig) -> Optional[float]:
        params = dict(getattr(config, "gpu_ivf_placement_params", None) or {})
        path = params.get("profile_path")
        if not path:
            try:
                from .placement import DEFAULT_HOT_PROFILE_PATH

                path = str(DEFAULT_HOT_PROFILE_PATH)
            except Exception:
                path = ""
        if not path:
            return None
        try:
            with open(path, encoding="utf-8") as f:
                data = json.load(f)
            value = data.get("profile_oracle_fraction")
            if value is None:
                value = data.get("oracle_fraction")
            if value is None:
                by_capacity = data.get("oracle_by_capacity_lists")
                if isinstance(by_capacity, dict):
                    # Use the largest recorded capacity as a conservative
                    # target until the runtime loaded-list count is known.
                    items = sorted((int(k), float(v)) for k, v in by_capacity.items())
                    if items:
                        value = items[-1][1]
            if value is None:
                return None
            value = float(value)
            return value if value > 0.0 else None
        except Exception as exc:
            logger.debug("stable swap profile oracle target unavailable: %s", exc)
            return None

    def start(self) -> None:
        self._sync_cache_from_index(force=True)
        self._thread.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        self._stop.set()
        self._window_event.set()
        self._thread.join(timeout=timeout)

    def _record(self, event: Dict[str, Any]) -> None:
        logger_obj = getattr(self._engine, "_schedule_profile_logger", None)
        if logger_obj is not None:
            logger_obj.record(event)

    def _trim_candidate_pools_locked(self) -> None:
        if len(self._hot_pool) > self._candidate_pool_limit:
            hot_items = sorted(
                self._hot_pool.items(),
                key=lambda kv: (
                    float(kv[1].get("value", 0.0)),
                    float(kv[1].get("heat", 0.0)),
                    int(kv[1].get("last_probe_seq", 0)),
                ),
                reverse=True,
            )[: self._candidate_pool_limit]
            self._hot_pool = {int(k): v for k, v in hot_items}
        if len(self._cold_pool) > self._candidate_pool_limit:
            cold_items = sorted(
                self._cold_pool.items(),
                key=lambda kv: (
                    float(kv[1].get("value", 0.0)),
                    float(kv[1].get("heat", 0.0)),
                    int(kv[1].get("last_probe_seq", 0)),
                    -int(kv[1].get("size", 0)),
                ),
            )[: self._candidate_pool_limit]
            self._cold_pool = {int(k): v for k, v in cold_items}

    @staticmethod
    def _bytes_to_mb(nbytes: int) -> float:
        return float(max(0, int(nbytes))) / float(1024 * 1024)

    def _estimate_swap_cost_ms(self, load_bytes: int, evict_bytes: int) -> float:
        return (
            self._bytes_to_mb(load_bytes) * float(self._load_ms_per_mb)
            + self._bytes_to_mb(evict_bytes) * float(self._evict_ms_per_mb)
        )

    def _update_cost_model(self, *, op: str, elapsed_ms: float, nbytes: int) -> None:
        mb = self._bytes_to_mb(int(nbytes))
        if mb <= 0 or elapsed_ms <= 0:
            return
        observed = float(elapsed_ms) / mb
        if op == "load":
            self._load_ms_per_mb = (
                (1.0 - self._COST_EWMA_ALPHA) * float(self._load_ms_per_mb)
                + self._COST_EWMA_ALPHA * observed
            )
        elif op == "evict":
            self._evict_ms_per_mb = (
                (1.0 - self._COST_EWMA_ALPHA) * float(self._evict_ms_per_mb)
                + self._COST_EWMA_ALPHA * observed
            )

    def _prune_migration_history_locked(self, now: float) -> None:
        cutoff = now - 60.0
        while self._migration_history and float(self._migration_history[0][0]) < cutoff:
            self._migration_history.popleft()

    def _migration_budget_locked(self, now: float) -> Tuple[int, int, int]:
        self._prune_migration_history_locked(now)
        used_bytes = sum(int(item[1]) for item in self._migration_history)
        used_rounds = len(self._migration_history)
        remaining_bytes = (
            max(0, int(self._max_bytes_per_minute) - int(used_bytes))
            if self._max_bytes_per_minute > 0
            else 2**63 - 1
        )
        remaining_rounds = (
            max(0, int(self._max_rounds_per_minute) - int(used_rounds))
            if self._max_rounds_per_minute > 0
            else 2**31 - 1
        )
        return int(remaining_bytes), int(remaining_rounds), int(used_bytes)

    def _record_migration_locked(self, now: float, nbytes: int, nlists: int = 0) -> None:
        nbytes = int(max(0, nbytes))
        if nbytes <= 0:
            return
        self._prune_migration_history_locked(now)
        self._migration_history.append((float(now), nbytes, int(max(0, nlists))))

    def _pending_resize(self) -> bool:
        if bool(getattr(self._engine, "_infuma_budget_maintenance_active", False)):
            return True
        lock = getattr(self._engine, "_pending_shrink_bytes_lock", None)
        if lock is None:
            return False
        try:
            with lock:
                return int(getattr(self._engine, "_pending_shrink_bytes", 0) or 0) > 0
        except Exception:
            return False

    def _sync_cache_from_index(self, force: bool = False) -> bool:
        index = getattr(self._engine, "index", None)
        if index is None:
            return False
        list_sizes: Optional[List[int]] = None
        if force or not self._list_gpu_bytes:
            if not hasattr(faiss, "get_list_data_sizes"):
                return False
            try:
                list_sizes = [
                    int(x)
                    for x in np.asarray(faiss.get_list_data_sizes(index)).ravel().tolist()
                ]
            except Exception:
                return False
        try:
            nlist = int(getattr(index, "nlist", 0) or 0)
        except Exception:
            nlist = 0
        if nlist <= 0 and list_sizes is not None:
            nlist = len(list_sizes)
        if nlist <= 0:
            return False

        if not hasattr(faiss, "get_evicted_lists"):
            return False
        try:
            evicted = {int(x) for x in faiss.get_evicted_lists(index)}
        except Exception:
            return False

        pinned_ids = set()
        try:
            pinned_ids = set(getattr(self._engine, "_all_pinned_list_ids")())
        except Exception:
            pinned_ids = set()

        with self._cache_lock:
            if list_sizes is not None:
                self._list_gpu_bytes = list_sizes
            if not self._list_gpu_bytes:
                self._list_gpu_bytes = [0 for _ in range(nlist)]
            elif len(self._list_gpu_bytes) < nlist:
                self._list_gpu_bytes.extend([0 for _ in range(nlist - len(self._list_gpu_bytes))])
            self._evicted = {int(lid) for lid in evicted if 0 <= int(lid) < nlist}
            self._resident = {i for i in range(nlist) if i not in self._evicted}
            self._pinned_ids = {int(lid) for lid in pinned_ids}
            self._hot_pool = {}
            self._cold_pool = {}
            for lid in self._evicted:
                row = self._row_for_list_locked(lid)
                if row is not None and int(row.get("last_probe_seq", 0)) > 0:
                    self._hot_pool[int(lid)] = row
            for lid in self._resident:
                if lid in self._pinned_ids:
                    continue
                row = self._row_for_list_locked(lid)
                if row is not None:
                    self._cold_pool[int(lid)] = row
            self._trim_candidate_pools_locked()
            self._cache_ready = True
            self._cache_version += 1
        return True

    def _ensure_cache_ready(self) -> bool:
        with self._cache_lock:
            ready = self._cache_ready and bool(self._list_gpu_bytes)
        if ready:
            return True
        return self._sync_cache_from_index(force=True)

    def note_loaded(self, loaded: Dict[int, int]) -> None:
        if not loaded:
            return
        with self._cache_lock:
            for lid, nbytes in loaded.items():
                ilid = int(lid)
                if int(nbytes) <= 0:
                    continue
                self._resident.add(ilid)
                self._evicted.discard(ilid)
                self._hot_pool.pop(ilid, None)
                if ilid not in self._pinned_ids:
                    row = self._row_for_list_locked(ilid)
                    if row is not None:
                        self._cold_pool[ilid] = row
            self._trim_candidate_pools_locked()
            self._cache_version += 1

    def note_evicted(self, reclaimed: Dict[int, int]) -> None:
        if not reclaimed:
            return
        with self._cache_lock:
            for lid, nbytes in reclaimed.items():
                ilid = int(lid)
                if int(nbytes) <= 0:
                    continue
                self._evicted.add(ilid)
                self._resident.discard(ilid)
                self._cold_pool.pop(ilid, None)
                row = self._row_for_list_locked(ilid)
                if row is not None and int(row.get("last_probe_seq", 0)) > 0:
                    self._hot_pool[ilid] = row
            self._trim_candidate_pools_locked()
            self._cache_version += 1

    def record_probe_observations(self, probe_lists: Iterable[Any]) -> None:
        now = time.monotonic()
        with self._cache_lock:
            if not self._cache_ready:
                return
            evicted = self._evicted
            resident = self._resident
            for item in probe_lists:
                session_id: Optional[str] = None
                probes = item
                if isinstance(item, tuple) and len(item) >= 2:
                    session_id = str(item[0]) if item[0] else None
                    probes = item[1]
                self._probe_seq += 1
                try:
                    unique = {int(lid) for lid in probes if int(lid) >= 0}
                except Exception:
                    unique = set()
                for lid in unique:
                    self._probe_count[lid] = self._probe_count.get(lid, 0) + 1
                    self._last_probe_seq[lid] = self._probe_seq
                    self._last_probe_time[lid] = now
                    if session_id:
                        sessions = self._list_agent_sessions.setdefault(lid, set())
                        sessions.add(session_id)
                        key = (session_id, lid)
                        prev_seq = int(self._last_session_probe_seq.get(key, 0) or 0)
                        if prev_seq > 0 and (self._probe_seq - prev_seq) <= self._INTRA_SESSION_WINDOW:
                            self._intra_session_recent_hits[lid] = (
                                self._intra_session_recent_hits.get(lid, 0) + 1
                            )
                        self._last_session_probe_seq[key] = self._probe_seq
                    if lid in evicted:
                        self._new_hot_probes_since_plan += 1
                        row = self._row_for_list_locked(lid)
                        if row is not None:
                            self._hot_pool[lid] = row
                    elif lid in resident and lid not in self._pinned_ids:
                        row = self._row_for_list_locked(lid)
                        if row is not None:
                            self._cold_pool[lid] = row
            self._trim_candidate_pools_locked()
        if self._new_hot_probes_since_plan >= self._HOT_WAKE_THRESHOLD:
            with self._plan_lock:
                self._planner_requested = True
            self._window_event.set()

    def record_hit_observations(self, observations: Iterable[Tuple[int, int]]) -> None:
        if not self._hit_gate_enabled or self._profile_oracle_fraction is None:
            return
        changed = ""
        with self._cache_lock:
            for probes, hits in observations:
                p = max(0, int(probes or 0))
                h = max(0, int(hits or 0))
                if p <= 0:
                    continue
                self._hit_window.append((p, min(h, p)))
                self._hit_window_requests += 1
                self._hit_window_probes += p
                self._hit_window_hits += min(h, p)
            while self._hit_window_requests > self._hit_gate_window_requests and self._hit_window:
                old_p, old_h = self._hit_window.popleft()
                self._hit_window_requests -= 1
                self._hit_window_probes -= int(old_p)
                self._hit_window_hits -= int(old_h)
            if self._hit_window_probes <= 0:
                return
            observed = float(self._hit_window_hits) / float(self._hit_window_probes)
            target = float(self._profile_oracle_fraction)
            ratio = observed / target if target > 0.0 else 0.0
            previous = bool(self._hit_gate_paused)
            if not previous and ratio >= self._hit_gate_pause_ratio:
                self._hit_gate_paused = True
                changed = "pause"
            elif previous and ratio <= self._hit_gate_resume_ratio:
                self._hit_gate_paused = False
                changed = "resume"
            paused = bool(self._hit_gate_paused)
        event = {
            "event": "stable_swap_hit_gate_update",
            "policy": self._policy,
            "observed_hit_fraction": observed,
            "profile_oracle_fraction": target,
            "oracle_ratio": ratio,
            "pause_ratio": self._hit_gate_pause_ratio,
            "resume_ratio": self._hit_gate_resume_ratio,
            "window_requests": int(self._hit_window_requests),
            "window_probes": int(self._hit_window_probes),
            "window_hits": int(self._hit_window_hits),
            "paused": bool(paused),
        }
        self._record(event)
        if changed:
            self._record({
                **event,
                "event": f"stable_swap_hit_gate_{changed}",
                "pause_reason": "oracle_ratio_threshold",
            })

    def update_queued_demand(self, request_hint_pairs: Iterable[Tuple[Optional[str], Iterable[int]]]) -> None:
        demand: Dict[int, int] = {}
        session_by_list: Dict[int, set] = {}
        for session_id, hints in request_hint_pairs:
            sid = str(session_id) if session_id else None
            try:
                unique = {int(lid) for lid in hints if int(lid) >= 0}
            except Exception:
                unique = set()
            for lid in unique:
                demand[lid] = demand.get(lid, 0) + 1
                if sid:
                    session_by_list.setdefault(lid, set()).add(sid)
        signature = tuple(sorted((int(k), int(v)) for k, v in demand.items()))
        with self._cache_lock:
            if signature == self._last_queued_demand_signature:
                return
            self._last_queued_demand_signature = signature
            self._queued_demand = demand
            for lid, sessions in session_by_list.items():
                self._list_agent_sessions.setdefault(lid, set()).update(sessions)
            for lid in set(demand) | set(self._hot_pool) | set(self._cold_pool):
                row = self._row_for_list_locked(lid)
                if row is None:
                    self._hot_pool.pop(lid, None)
                    self._cold_pool.pop(lid, None)
                elif lid in self._evicted:
                    self._hot_pool[lid] = row
                    self._cold_pool.pop(lid, None)
                elif lid in self._resident and lid not in self._pinned_ids:
                    self._cold_pool[lid] = row
                    self._hot_pool.pop(lid, None)
            self._trim_candidate_pools_locked()
            self._cache_version += 1
        if demand:
            with self._plan_lock:
                self._planner_requested = True
            self._window_event.set()

    def notify_window(
        self,
        *,
        batch_size: int = 0,
        pending_count: int = 0,
        queue_depth: int = 0,
        search_us: int = 0,
    ) -> None:
        with self._window_lock:
            self._pending_window = {
                "trigger": "batch_tail",
                "batch_size": int(batch_size),
                "pending_count": int(pending_count),
                "queue_depth": int(queue_depth),
                "search_us": int(search_us),
                "created_ts": time.monotonic(),
            }
            self._pending_window_count += 1
        self._window_event.set()

    def try_bootstrap_before_search(
        self,
        *,
        batch_size: int = 0,
        pending_count: int = 0,
        queue_depth: int = 0,
        protected_probe_ids: Optional[Iterable[int]] = None,
    ) -> None:
        if not self._bootstrap_active():
            return
        queue_limit = int(max(1, self._bootstrap_queue_factor * float(self._max_batch_size)))
        if int(queue_depth) > queue_limit:
            self._record({
                "event": "stable_swap_round",
                "policy": self._policy,
                "trigger": "bootstrap_pre_search",
                "bootstrap": True,
                "skip_reason": "bootstrap_queue_gate",
                "queue_depth": int(queue_depth),
                "queue_limit": int(queue_limit),
            })
            return
        self._prepare_plan(
            trigger="bootstrap_pre_search",
            bootstrap=True,
            protected_probe_ids=protected_probe_ids,
        )
        self._execute_ready_plan(
            trigger="bootstrap_pre_search",
            window={
                "batch_size": int(batch_size),
                "pending_count": int(pending_count),
                "queue_depth": int(queue_depth),
                "search_us": 0,
            },
        )

    def _pop_window(self) -> Optional[Dict[str, Any]]:
        with self._window_lock:
            window = self._pending_window
            count = self._pending_window_count
            self._pending_window = None
            self._pending_window_count = 0
        if window is not None:
            window = dict(window)
            window["coalesced_windows"] = int(max(0, count - 1))
        return window

    def _list_size(self, lid: int) -> int:
        if 0 <= int(lid) < len(self._list_gpu_bytes):
            return int(self._list_gpu_bytes[int(lid)])
        return 0

    def _agent_value_components_locked(self, lid: int, size: int) -> Dict[str, float]:
        count = int(self._probe_count.get(int(lid), 0) or 0)
        sessions = self._list_agent_sessions.get(int(lid), set()) or set()
        intra_hits = int(self._intra_session_recent_hits.get(int(lid), 0) or 0)
        queued = int(self._queued_demand.get(int(lid), 0) or 0)
        global_heat = math.log1p(float(count))
        intra_agent_recency = math.log1p(float(intra_hits))
        inter_agent_sharing = math.log1p(float(len(sessions)))
        queued_demand = math.log1p(float(queued))
        value_raw = (
            global_heat
            + 1.5 * intra_agent_recency
            + inter_agent_sharing
            + 2.0 * queued_demand
        )
        expected_probe_hits = value_raw
        denom = float(max(int(size), self._MIN_SIZE_BYTES))
        density = value_raw * float(self._MIN_SIZE_BYTES) / denom
        return {
            "global_heat": float(global_heat),
            "intra_agent_recency": float(intra_agent_recency),
            "inter_agent_sharing": float(inter_agent_sharing),
            "queued_demand": float(queued_demand),
            "agent_session_count": float(len(sessions)),
            "active_agent_count": float(len(sessions)),
            "queued_agent_demand": float(queued),
            "intra_session_recent_hits": float(intra_hits),
            "value_raw": float(value_raw),
            "expected_probe_hits": float(expected_probe_hits),
            "value": float(density),
        }

    def _row_for_list_locked(self, lid: int) -> Optional[Dict[str, Any]]:
        ilid = int(lid)
        size = self._list_size(ilid)
        if size <= 0:
            return None
        components = self._agent_value_components_locked(ilid, size)
        return {
            "list_id": ilid,
            "size": int(size),
            "heat": float(components["global_heat"]),
            "value": float(components["value"]),
            "last_probe_seq": int(self._last_probe_seq.get(ilid, 0)),
            "last_probe_time": float(self._last_probe_time.get(ilid, 0.0)),
            **components,
        }

    def _active_cooldown_ids(self, cooldown_map: Dict[int, float], now: float) -> set:
        if self._cooldown_s <= 0:
            return {int(lid) for lid in cooldown_map}
        active = set()
        for lid, ts in list(cooldown_map.items()):
            if now - float(ts) < self._cooldown_s:
                active.add(int(lid))
            else:
                cooldown_map.pop(int(lid), None)
        return active

    def _candidate_snapshots(
        self,
        now: float,
        protected_ids: Optional[Iterable[int]] = None,
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, Any]]:
        protected = set()
        if protected_ids is not None:
            try:
                protected = {int(lid) for lid in protected_ids if int(lid) >= 0}
            except Exception:
                protected = set()
        with self._cache_lock:
            resident = set(self._resident)
            evicted = set(self._evicted)
            pinned = set(self._pinned_ids)
            probe_seq = int(self._probe_seq)
            cache_version = int(self._cache_version)
            zero_evict = self._active_cooldown_ids(self._zero_byte_evict_ts, now)
            zero_load = self._active_cooldown_ids(self._zero_byte_load_ts, now)
            load_error = self._active_cooldown_ids(self._load_error_ts, now)
            last_loaded = dict(self._last_loaded_ts)
            last_evicted = dict(self._last_evicted_ts)
            recent_floor = max(0, probe_seq - self._RECENT_PROBE_WINDOW)
            protected_loaded = {
                int(lid)
                for lid, ts in last_loaded.items()
                if self._protect_s > 0 and now - float(ts) < self._protect_s
            }
            recent_evicted = {
                int(lid)
                for lid, ts in last_evicted.items()
                if self._cooldown_s > 0 and now - float(ts) < self._cooldown_s
            }

            hot_rows = []
            stale_hot = []
            for lid, row in self._hot_pool.items():
                ilid = int(lid)
                if (
                    ilid not in evicted
                    or ilid in zero_load
                    or ilid in load_error
                    or int(row.get("last_probe_seq", 0)) < recent_floor
                ):
                    stale_hot.append(ilid)
                    continue
                refreshed = self._row_for_list_locked(ilid)
                if refreshed is not None:
                    refreshed["recent_evicted"] = bool(ilid in recent_evicted)
                    hot_rows.append(refreshed)
                    self._hot_pool[ilid] = refreshed
            for lid in stale_hot:
                self._hot_pool.pop(lid, None)

            cold_rows = []
            stale_cold = []
            for lid, row in self._cold_pool.items():
                ilid = int(lid)
                if (
                    ilid not in resident
                    or ilid in pinned
                    or ilid in protected
                    or ilid in zero_evict
                    or ilid in protected_loaded
                ):
                    stale_cold.append(ilid)
                    continue
                refreshed = self._row_for_list_locked(ilid)
                if refreshed is not None:
                    cold_rows.append(refreshed)
                    self._cold_pool[ilid] = refreshed
            for lid in stale_cold:
                self._cold_pool.pop(lid, None)

        hot_rows.sort(
            key=lambda r: (float(r["value"]), float(r["heat"]), int(r["last_probe_seq"])),
            reverse=True,
        )
        hot_rows = hot_rows[: self._hot_candidate_k]
        cold_rows.sort(key=lambda r: (float(r["value"]), float(r["heat"]), int(r["last_probe_seq"]), -int(r["size"])))
        cold_rows = cold_rows[: self._cold_candidate_k]

        meta = {
            "pinned_filtered_lists": len(resident & pinned),
            "protected_probe_filtered_lists": len(resident & protected),
            "zero_byte_cooldown_filtered": len(resident & zero_evict),
            "load_cooldown_filtered": len(evicted & (zero_load | load_error)),
            "protected_filtered_lists": len(resident & protected_loaded),
            "recent_evicted_hot_candidates": len(evicted & recent_evicted),
            "resident_candidates": len(resident - pinned - zero_evict),
            "evicted_candidates": len(evicted),
            "hot_candidates": len(hot_rows),
            "cold_candidates": len(cold_rows),
            "cache_resident_lists": len(resident),
            "cache_evicted_lists": len(evicted),
            "cache_version": cache_version,
            "new_hot_probes_since_plan": int(self._new_hot_probes_since_plan),
            "agent_hot_candidates": sum(1 for r in hot_rows if float(r.get("agent_session_count", 0.0)) > 0.0),
            "queued_agent_demand_lists": sum(1 for r in hot_rows if float(r.get("queued_agent_demand", 0.0)) > 0.0),
        }
        return hot_rows, cold_rows, meta

    def _chunk_holes(self) -> List[Dict[str, Any]]:
        holes: List[Dict[str, Any]] = []
        resources = getattr(self._engine, "_gpu_resources", None) or []
        devices = getattr(self._engine, "_gpu_device_ids", None) or []
        if not resources or not devices or not hasattr(faiss, "get_chunk_info"):
            return holes
        for res, dev in zip(resources, devices):
            if res is None:
                continue
            try:
                chunks = faiss.get_chunk_info(res, int(dev)) or []
            except Exception:
                continue
            for chunk in chunks:
                try:
                    capacity = int(chunk.get("max_contiguous_free_bytes", chunk.get("free_bytes", 0)) or 0)
                    if capacity <= 0:
                        continue
                    holes.append({
                        "capacity": capacity,
                        "origin": "existing",
                        "device": int(dev),
                        "chunk_id": int(chunk.get("chunk_id", -1)),
                    })
                except Exception:
                    continue
        return holes

    @staticmethod
    def _place_one(row: Dict[str, Any], holes: List[Dict[str, Any]]) -> Optional[Tuple[int, str]]:
        size = int(row.get("size", 0) or 0)
        best_idx: Optional[int] = None
        best_capacity: Optional[int] = None
        for i, hole in enumerate(holes):
            capacity = int(hole.get("capacity", 0) or 0)
            if capacity >= size and (best_capacity is None or capacity < best_capacity):
                best_idx = i
                best_capacity = capacity
        if best_idx is None:
            return None
        origin = str(holes[best_idx].get("origin", "unknown"))
        holes[best_idx]["capacity"] = int(holes[best_idx].get("capacity", 0) or 0) - size
        return best_idx, origin

    def _bfd_load_existing(
        self,
        hot_rows: List[Dict[str, Any]],
        holes: List[Dict[str, Any]],
        max_lists: Optional[int] = None,
        max_bytes: Optional[int] = None,
    ) -> Tuple[List[Dict[str, Any]], int]:
        max_lists = self._max_lists if max_lists is None else int(max_lists)
        max_bytes = self._max_bytes if max_bytes is None else int(max_bytes)
        selected: List[Dict[str, Any]] = []
        loaded_bytes = 0
        for row in sorted(hot_rows, key=lambda r: int(r["size"]), reverse=True):
            if len(selected) >= max_lists:
                break
            size = int(row["size"])
            if loaded_bytes + size > max_bytes:
                continue
            placed = self._place_one(row, holes)
            if placed is None:
                continue
            selected.append(row)
            loaded_bytes += size
        return selected, loaded_bytes

    def _plan_backoff_remaining(self, now: float) -> float:
        if now >= self._next_plan_time:
            return 0.0
        with self._cache_lock:
            changed = self._cache_version != self._last_plan_cache_version
            hot_ready = self._new_hot_probes_since_plan >= self._HOT_WAKE_THRESHOLD
        if changed or hot_ready:
            return 0.0
        return max(0.0, self._next_plan_time - now)

    def _set_no_benefit_backoff(self) -> None:
        self._no_benefit_streak += 1
        delay = min(self._MAX_NO_BENEFIT_BACKOFF_S, 0.5 * (2 ** min(5, self._no_benefit_streak - 1)))
        self._next_plan_time = time.monotonic() + delay

    def _set_search_busy_backoff(self) -> None:
        self._search_busy_streak += 1
        delay = min(self._MAX_SEARCH_BUSY_BACKOFF_S, 0.25 * (2 ** min(5, self._search_busy_streak - 1)))
        self._next_plan_time = time.monotonic() + delay

    def _clear_success_backoff(self) -> None:
        self._no_benefit_streak = 0
        self._search_busy_streak = 0
        self._next_plan_time = 0.0

    def _bootstrap_active(self, now: Optional[float] = None) -> bool:
        if not self._bootstrap_enabled:
            return False
        now = time.monotonic() if now is None else float(now)
        if (
            self._bootstrap_duration_s > 0.0
            and now - float(self._bootstrap_start_ts) > self._bootstrap_duration_s
        ):
            return False
        if (
            self._bootstrap_max_batches > 0
            and int(self._bootstrap_batches) >= int(self._bootstrap_max_batches)
        ):
            return False
        if (
            self._bootstrap_max_bytes_total > 0
            and int(self._bootstrap_migrated_bytes) >= int(self._bootstrap_max_bytes_total)
        ):
            return False
        return True

    def _plan(
        self,
        *,
        bootstrap: bool = False,
        protected_probe_ids: Optional[Iterable[int]] = None,
    ) -> Tuple[List[int], List[int], Dict[str, Any]]:
        now = time.monotonic()
        bootstrap = bool(bootstrap and self._bootstrap_active(now))
        max_bytes = self._max_bytes
        max_lists = self._max_lists
        max_evict_lists = self._max_evict_lists
        evict_required_enabled = self._evict_required_enabled
        if bootstrap:
            if self._bootstrap_max_bytes_per_round > 0:
                max_bytes = min(max_bytes, self._bootstrap_max_bytes_per_round)
            if self._bootstrap_max_lists_per_round > 0:
                max_lists = min(max_lists, self._bootstrap_max_lists_per_round)
            evict_required_enabled = True
        if max_bytes <= 0 or max_lists <= 0:
            return [], [], {"skip_reason": "disabled_limits"}
        cache_start = time.monotonic()
        if not self._ensure_cache_ready():
            return [], [], {
                "skip_reason": "missing_stats_or_sizes",
                "cache_ms": (time.monotonic() - cache_start) * 1000.0,
            }
        cache_ms = (time.monotonic() - cache_start) * 1000.0
        hot_start = time.monotonic()
        hot_rows, cold_rows, meta_base = self._candidate_snapshots(
            now,
            protected_ids=protected_probe_ids,
        )
        hot_select_ms = (time.monotonic() - hot_start) * 1000.0
        cold_select_ms = 0.0

        if not hot_rows:
            return [], [], {
                **meta_base,
                "skip_reason": "empty_hot_candidates",
                "cache_ms": cache_ms,
                "hot_select_ms": hot_select_ms,
                "cold_select_ms": cold_select_ms,
                "bfd_ms": 0.0,
                "validate_ms": 0.0,
                "hot_candidates_considered": 0,
                "cold_candidates_considered": len(cold_rows),
            }

        bfd_start = time.monotonic()
        holes = self._chunk_holes()
        initial_hole_bytes = sum(int(h.get("capacity", 0) or 0) for h in holes)
        with self._cache_lock:
            migration_remaining_bytes, migration_remaining_rounds, migration_used_bytes = (
                self._migration_budget_locked(time.monotonic())
            )
        if bootstrap and self._bootstrap_max_bytes_total > 0:
            remaining_bootstrap_bytes = max(
                0,
                int(self._bootstrap_max_bytes_total)
                - int(self._bootstrap_migrated_bytes),
            )
            migration_remaining_bytes = min(
                int(migration_remaining_bytes),
                int(remaining_bootstrap_bytes),
            )
        selected_existing, existing_bytes = self._bfd_load_existing(
            hot_rows,
            holes,
            max_lists=max_lists,
            max_bytes=max_bytes,
        )
        selected_load_by_id = {int(r["list_id"]): dict(r, load_origin="existing_hole") for r in selected_existing}
        selected_cold: List[Dict[str, Any]] = []
        planned_load_bytes = int(existing_bytes)
        planned_free_bytes = 0

        cold_pool = list(cold_rows)
        remaining_hot = [
            r for r in hot_rows if int(r["list_id"]) not in selected_load_by_id
        ]
        for hot_row in sorted(remaining_hot, key=lambda r: int(r["size"]), reverse=True):
            if len(selected_load_by_id) >= max_lists:
                break
            hot_size = int(hot_row["size"])
            if planned_load_bytes + hot_size > max_bytes:
                continue

            placed = self._place_one(hot_row, holes)
            if placed is None:
                if not evict_required_enabled:
                    continue
                if len(selected_cold) >= max_evict_lists:
                    continue
                if bool(hot_row.get("recent_evicted")):
                    continue
                victim_idx: Optional[int] = None
                victim_key: Optional[Tuple[float, int, int]] = None
                for i, cold_row in enumerate(cold_pool):
                    if int(cold_row["size"]) < hot_size:
                        continue
                    if float(hot_row["value"]) <= float(cold_row["value"]) + self._min_gain:
                        continue
                    key = (float(cold_row["value"]), int(cold_row["size"]), int(cold_row["list_id"]))
                    if victim_key is None or key < victim_key:
                        victim_idx = i
                        victim_key = key
                if victim_idx is None:
                    continue
                victim = cold_pool.pop(victim_idx)
                selected_cold.append(victim)
                planned_free_bytes += int(victim["size"])
                holes.append({
                    "capacity": int(victim["size"]),
                    "origin": "evict_created",
                    "victim_list_id": int(victim["list_id"]),
                })
                placed = self._place_one(hot_row, holes)
            if placed is None:
                continue
            _, origin = placed
            selected_load_by_id[int(hot_row["list_id"])] = dict(hot_row, load_origin=origin)
            planned_load_bytes += hot_size

        selected_hot = list(selected_load_by_id.values())
        existing_hole_load_ids = [
            int(r["list_id"]) for r in selected_hot if r.get("load_origin") == "existing_hole"
        ]
        evict_required_load_ids = [
            int(r["list_id"]) for r in selected_hot if r.get("load_origin") != "existing_hole"
        ]
        existing_hole_planned_bytes = sum(
            int(r["size"]) for r in selected_hot if r.get("load_origin") == "existing_hole"
        )
        evict_required_planned_bytes = sum(
            int(r["size"]) for r in selected_hot if r.get("load_origin") != "existing_hole"
        )

        hot_value_sum = sum(float(r["value"]) for r in selected_hot)
        cold_value_sum = sum(float(r["value"]) for r in selected_cold)
        hot_probe_gain = sum(float(r.get("expected_probe_hits", r.get("value_raw", 0.0))) for r in selected_hot)
        cold_probe_loss = sum(float(r.get("expected_probe_hits", r.get("value_raw", 0.0))) for r in selected_cold)
        expected_saved_ms = max(0.0, hot_probe_gain - cold_probe_loss) * float(self._saved_ms_per_probe)
        estimated_cost_ms = self._estimate_swap_cost_ms(planned_load_bytes, planned_free_bytes)
        estimated_execute_ms = estimated_cost_ms
        net_gain_ms = expected_saved_ms - estimated_cost_ms
        benefit_cost_ratio = (
            expected_saved_ms / estimated_cost_ms
            if estimated_cost_ms > 0.0
            else (1.0e9 if expected_saved_ms > 0.0 else 0.0)
        )
        intra_value_sum = sum(float(r.get("intra_agent_recency", 0.0)) for r in selected_hot)
        inter_value_sum = sum(float(r.get("inter_agent_sharing", 0.0)) for r in selected_hot)
        queued_value_sum = sum(float(r.get("queued_demand", 0.0)) for r in selected_hot)
        fill_ratio = (
            float(evict_required_planned_bytes) / float(planned_free_bytes)
            if planned_free_bytes > 0 else 1.0
        )
        loaded_to_evicted_ratio = (
            float(evict_required_planned_bytes) / float(planned_free_bytes)
            if planned_free_bytes > 0 else 1.0
        )
        bfd_ms = (time.monotonic() - bfd_start) * 1000.0
        validate_start = time.monotonic()
        validate_ms = (time.monotonic() - validate_start) * 1000.0

        load_ids = [int(r["list_id"]) for r in selected_hot]
        evict_ids = [int(r["list_id"]) for r in selected_cold]
        plan_kind = "evict_required" if evict_ids else "existing_hole_only"
        migrated_bytes_est = int(planned_load_bytes + planned_free_bytes)
        evict_fill_ratio_pass = bool(fill_ratio >= self._min_evict_fill_ratio)
        loaded_to_evicted_ratio_pass = bool(
            loaded_to_evicted_ratio >= self._min_loaded_to_evicted_ratio
        )
        latency_objective_pass = bool(
            load_ids
            and expected_saved_ms >= estimated_cost_ms * self._min_benefit_cost_ratio
            and net_gain_ms >= self._min_net_gain_ms
            and (
                self._execute_budget_ms <= 0.0
                or estimated_execute_ms <= self._execute_budget_ms
            )
        )
        skip_reason = ""
        cost_gate_skip_reason = ""
        if not load_ids:
            skip_reason = "no_beneficial_swap"
        elif migration_remaining_rounds <= 0 or migrated_bytes_est > migration_remaining_bytes:
            skip_reason = "migration_budget_exhausted"
        elif not latency_objective_pass:
            if estimated_execute_ms > self._execute_budget_ms > 0.0:
                cost_gate_skip_reason = "execute_budget_exceeded"
            elif net_gain_ms < self._min_net_gain_ms:
                cost_gate_skip_reason = "net_gain_too_low"
            elif expected_saved_ms < estimated_cost_ms * self._min_benefit_cost_ratio:
                cost_gate_skip_reason = "benefit_cost_ratio_too_low"
            else:
                cost_gate_skip_reason = "latency_objective_failed"
            skip_reason = cost_gate_skip_reason
        elif evict_ids and self._hit_gate_paused:
            skip_reason = "hit_gate_paused"
        elif evict_ids and not evict_required_enabled:
            skip_reason = "evict_required_disabled"
        elif evict_ids and hot_value_sum <= cold_value_sum + self._min_gain:
            skip_reason = "no_beneficial_swap"
        elif evict_ids and not evict_fill_ratio_pass:
            skip_reason = "low_fill_ratio"
        elif evict_ids and not loaded_to_evicted_ratio_pass:
            skip_reason = "low_loaded_to_evicted_ratio"

        meta = {
            "policy": self._policy,
            "bootstrap": bool(bootstrap),
            "plan_kind": plan_kind,
            "evict_required_enabled": bool(evict_required_enabled),
            "selected_load_lists": len(load_ids),
            "selected_evict_lists": len(evict_ids),
            "planned_load_bytes": int(planned_load_bytes),
            "planned_free_bytes": int(planned_free_bytes),
            "hot_value_max": float(selected_hot[0]["value"]) if selected_hot else 0.0,
            "hot_value_min": float(selected_hot[-1]["value"]) if selected_hot else 0.0,
            "cold_value_max": max((float(r["value"]) for r in selected_cold), default=0.0),
            "cold_value_min": min((float(r["value"]) for r in selected_cold), default=0.0),
            "hot_value_sum": float(hot_value_sum),
            "cold_value_sum": float(cold_value_sum),
            "predicted_gain": float(hot_value_sum - cold_value_sum),
            "predicted_cold_loss": float(cold_value_sum),
            "fill_ratio": float(fill_ratio),
            "evict_fill_ratio_pass": bool(evict_fill_ratio_pass),
            "loaded_to_evicted_ratio": float(loaded_to_evicted_ratio),
            "loaded_to_evicted_ratio_pass": bool(loaded_to_evicted_ratio_pass),
            "expected_probe_gain": float(max(0.0, hot_probe_gain - cold_probe_loss)),
            "expected_saved_ms": float(expected_saved_ms),
            "estimated_cost_ms": float(estimated_cost_ms),
            "estimated_execute_ms": float(estimated_execute_ms),
            "net_gain_ms": float(net_gain_ms),
            "benefit_cost_ratio": float(benefit_cost_ratio),
            "latency_objective_pass": bool(latency_objective_pass),
            "cost_gate_skip_reason": cost_gate_skip_reason,
            "load_ms_per_mb": float(self._load_ms_per_mb),
            "evict_ms_per_mb": float(self._evict_ms_per_mb),
            "stable_swap_gain_intra_agent": float(intra_value_sum),
            "stable_swap_gain_inter_agent": float(inter_value_sum),
            "stable_swap_gain_queued_demand": float(queued_value_sum),
            "initial_hole_bytes": int(initial_hole_bytes),
            "existing_hole_load_lists": len(existing_hole_load_ids),
            "existing_hole_planned_bytes": int(existing_hole_planned_bytes),
            "evict_required_load_lists": len(evict_required_load_ids),
            "evict_required_planned_bytes": int(evict_required_planned_bytes),
            "existing_hole_bytes_used": int(existing_hole_planned_bytes),
            "evict_created_hole_bytes_used": int(evict_required_planned_bytes),
            "existing_hole_load_ids": existing_hole_load_ids,
            "evict_required_load_ids": evict_required_load_ids,
            "migration_budget_remaining_bytes": int(migration_remaining_bytes),
            "rounds_budget_remaining": int(migration_remaining_rounds),
            "migration_budget_used_bytes": int(migration_used_bytes),
            "bootstrap_active": bool(self._bootstrap_active(now)),
            "bootstrap_batches": int(self._bootstrap_batches),
            "bootstrap_migrated_bytes": int(self._bootstrap_migrated_bytes),
            "hit_gate_paused": bool(self._hit_gate_paused),
            "profile_oracle_fraction": (
                float(self._profile_oracle_fraction)
                if self._profile_oracle_fraction is not None
                else 0.0
            ),
            "cache_ms": cache_ms,
            "hot_select_ms": hot_select_ms,
            "cold_select_ms": cold_select_ms,
            "bfd_ms": bfd_ms,
            "validate_ms": validate_ms,
            "hot_candidates_considered": len(hot_rows),
            "cold_candidates_considered": len(cold_rows),
            "no_benefit_backoff_ms": max(0.0, (self._next_plan_time - now) * 1000.0),
            **meta_base,
        }
        if skip_reason:
            meta["skip_reason"] = skip_reason
        return load_ids, evict_ids, meta

    def _validate_plan_against_cache(
        self,
        load_ids: List[int],
        evict_ids: List[int],
        meta: Dict[str, Any],
    ) -> Tuple[List[int], List[int], str]:
        with self._cache_lock:
            resident = set(self._resident)
            evicted = set(self._evicted)
            pinned = set(self._pinned_ids)
        load_now = [int(lid) for lid in load_ids if int(lid) in evicted]
        evict_now = [int(lid) for lid in evict_ids if int(lid) in resident and int(lid) not in pinned]
        if len(load_now) != len(load_ids):
            return load_now, evict_now, "plan_stale_load_residency"
        if len(evict_now) != len(evict_ids):
            return load_now, evict_now, "plan_stale_evict_residency"

        holes = self._chunk_holes()
        for lid in evict_now:
            holes.append({
                "capacity": self._list_size(int(lid)),
                "origin": "evict_created",
                "victim_list_id": int(lid),
            })
        rows = [
            {"list_id": int(lid), "size": self._list_size(int(lid))}
            for lid in load_now
        ]
        for row in sorted(rows, key=lambda r: int(r["size"]), reverse=True):
            if int(row["size"]) <= 0:
                return load_now, evict_now, "missing_list_size"
            if self._place_one(row, holes) is None:
                return load_now, evict_now, "fragmentation_mismatch"
        return load_now, evict_now, ""

    def _prepare_plan(
        self,
        *,
        trigger: str = "planner",
        bootstrap: bool = False,
        protected_probe_ids: Optional[Iterable[int]] = None,
    ) -> None:
        if self._pending_resize():
            self._record({
                "event": "stable_swap_plan_prepare",
                "policy": self._policy,
                "skip_reason": "resize_pending",
                "trigger": str(trigger),
                "bootstrap": bool(bootstrap),
            })
            return
        now = time.monotonic()
        if (
            not bootstrap
            and
            self._min_plan_interval_s > 0.0
            and now - float(self._last_plan_attempt_ts) < self._min_plan_interval_s
        ):
            self._record({
                "event": "stable_swap_plan_prepare",
                "policy": self._policy,
                "skip_reason": "plan_interval_debounce",
                "trigger": str(trigger),
                "bootstrap": bool(bootstrap),
                "min_plan_interval_ms": self._min_plan_interval_s * 1000.0,
            })
            return
        self._last_plan_attempt_ts = now
        backoff_remaining = self._plan_backoff_remaining(now)
        if backoff_remaining > 0 and not bootstrap:
            self._record({
                "event": "stable_swap_plan_prepare",
                "policy": self._policy,
                "skip_reason": "no_benefit_backoff",
                "trigger": str(trigger),
                "bootstrap": bool(bootstrap),
                "no_benefit_backoff_ms": backoff_remaining * 1000.0,
                "new_hot_probes_since_plan": int(self._new_hot_probes_since_plan),
            })
            return
        plan_start = time.monotonic()
        load_ids, evict_ids, meta = self._plan(
            bootstrap=bootstrap,
            protected_probe_ids=protected_probe_ids,
        )
        meta["plan_ms"] = (time.monotonic() - plan_start) * 1000.0
        meta["trigger"] = str(trigger)
        meta["bootstrap"] = bool(bootstrap)
        self._record({"event": "stable_swap_plan_prepare", **meta})
        with self._cache_lock:
            cache_version = int(self._cache_version)
            self._last_plan_cache_version = cache_version
            self._new_hot_probes_since_plan = 0
        if not load_ids or meta.get("skip_reason"):
            with self._plan_lock:
                self._pending_plan = None
            if meta.get("skip_reason") in (
                "no_beneficial_swap",
                "low_fill_ratio",
                "low_loaded_to_evicted_ratio",
                "benefit_cost_ratio_too_low",
                "net_gain_too_low",
                "execute_budget_exceeded",
                "latency_objective_failed",
                "migration_budget_exhausted",
                "hit_gate_paused",
            ):
                self._set_no_benefit_backoff()
            return
        with self._plan_lock:
            self._plan_id += 1
            self._pending_plan = {
                "plan_id": int(self._plan_id),
                "load_ids": list(load_ids),
                "evict_ids": list(evict_ids),
                "meta": dict(meta),
                "prepared_ts": time.monotonic(),
                "cache_version": int(cache_version),
            }
            self._planner_requested = False

    def _ready_plan(self) -> Optional[Dict[str, Any]]:
        with self._plan_lock:
            plan = self._pending_plan
            return dict(plan) if plan is not None else None

    def _clear_pending_plan(self, plan_id: Optional[int] = None) -> None:
        with self._plan_lock:
            if plan_id is None or (
                self._pending_plan is not None
                and int(self._pending_plan.get("plan_id", -1)) == int(plan_id)
            ):
                self._pending_plan = None

    def _execute_ready_plan(
        self,
        *,
        trigger: str = "batch_tail",
        window: Optional[Dict[str, Any]] = None,
    ) -> None:
        plan = self._ready_plan()
        if plan is None:
            self._record({
                "event": "stable_swap_round",
                "policy": self._policy,
                "skip_reason": "no_ready_plan",
                "trigger": str(trigger),
            })
            with self._plan_lock:
                self._planner_requested = True
            self._window_event.set()
            return
        load_ids = [int(x) for x in plan.get("load_ids", [])]
        evict_ids = [int(x) for x in plan.get("evict_ids", [])]
        meta = dict(plan.get("meta", {}) or {})
        plan_id = int(plan.get("plan_id", 0) or 0)
        meta["plan_id"] = plan_id
        meta["trigger"] = str(trigger)
        meta["ready_plan_age_ms"] = max(
            0.0, (time.monotonic() - float(plan.get("prepared_ts", time.monotonic()))) * 1000.0
        )
        if window:
            meta["window_batch_size"] = int(window.get("batch_size", 0) or 0)
            meta["window_pending_count"] = int(window.get("pending_count", 0) or 0)
            meta["window_queue_depth"] = int(window.get("queue_depth", 0) or 0)
            meta["window_search_us"] = int(window.get("search_us", 0) or 0)

        if self._pending_resize():
            self._record({"event": "stable_swap_round", **meta, "skip_reason": "resize_pending"})
            return
        plan_kind = str(meta.get("plan_kind", "existing_hole_only") or "existing_hole_only")
        queue_depth = int(meta.get("window_queue_depth", 0) or 0)
        if bool(meta.get("bootstrap", False)):
            queue_limit = int(max(1, self._bootstrap_queue_factor * float(self._max_batch_size)))
        else:
            queue_limit = (
                4 * int(self._max_batch_size)
                if plan_kind == "existing_hole_only"
                else int(self._max_batch_size)
            )
        if queue_depth > queue_limit:
            reason = (
                "queue_gate_existing_hole"
                if plan_kind == "existing_hole_only"
                else "queue_gate_evict_required"
            )
            self._record({
                "event": "stable_swap_round",
                **meta,
                "skip_reason": reason,
                "queue_gate_skip_reason": reason,
                "queue_depth": queue_depth,
                "queue_limit": queue_limit,
            })
            return
        planned_migration_bytes = int(meta.get("planned_load_bytes", 0) or 0) + int(
            meta.get("planned_free_bytes", 0) or 0
        )
        with self._cache_lock:
            remaining_bytes, remaining_rounds, used_bytes = self._migration_budget_locked(
                time.monotonic()
            )
        meta["migration_budget_remaining_bytes"] = int(remaining_bytes)
        meta["rounds_budget_remaining"] = int(remaining_rounds)
        meta["migration_budget_used_bytes"] = int(used_bytes)
        if remaining_rounds <= 0 or planned_migration_bytes > remaining_bytes:
            self._record({
                "event": "stable_swap_round",
                **meta,
                "skip_reason": "migration_budget_exhausted",
            })
            return

        lock = getattr(self._engine, "_search_lock", None)
        writer = getattr(lock, "writer", None)
        if not callable(writer):
            self._record({"event": "stable_swap_round", **meta, "skip_reason": "no_writer_lock"})
            return

        round_start = time.monotonic()
        lock_wait_start = round_start
        with writer(timeout_s=self._WINDOW_WRITER_TIMEOUT_S) as acquired:
            lock_wait_ms = (time.monotonic() - lock_wait_start) * 1000.0
            if not acquired:
                self._set_search_busy_backoff()
                self._record({
                    "event": "stable_swap_round",
                    **meta,
                    "skip_reason": "search_busy",
                    "lock_wait_ms": lock_wait_ms,
                })
                return
            if self._pending_resize():
                self._record({
                    "event": "stable_swap_round",
                    **meta,
                    "skip_reason": "resize_pending_after_lock",
                    "lock_wait_ms": lock_wait_ms,
                })
                return

            validate_start = time.monotonic()
            load_now, evict_now, stale_reason = self._validate_plan_against_cache(
                load_ids, evict_ids, meta
            )
            validate_ms = (time.monotonic() - validate_start) * 1000.0
            if stale_reason:
                self._clear_pending_plan(plan_id)
                self._record({
                    "event": "stable_swap_round",
                    **meta,
                    "skip_reason": stale_reason,
                    "stale_reason": stale_reason,
                    "lock_wait_ms": lock_wait_ms,
                    "validate_ms": validate_ms,
                    "total_ms": (time.monotonic() - round_start) * 1000.0,
                })
                return

            evicted_bytes = 0
            loaded_bytes = 0
            evict_error = ""
            load_error = ""
            round_skip_reason = ""
            zero_byte_evict_lists: List[int] = []
            zero_byte_load_lists: List[int] = []
            evicted_success_ids: List[int] = []
            loaded_success_ids: List[int] = []
            evict_success_lists = 0
            load_success_lists = 0
            evict_ms = 0.0
            load_ms = 0.0
            existing_hole_loaded_bytes = 0
            evict_required_loaded_bytes = 0
            if evict_now:
                try:
                    evict_start = time.monotonic()
                    evict_result = self._engine.evict_lists(evict_now)
                    evict_ms = (time.monotonic() - evict_start) * 1000.0
                    evicted_bytes = int(sum(int(v) for v in evict_result.values()))
                    evict_success_lists = sum(1 for v in evict_result.values() if int(v) > 0)
                    evicted_success_ids = [
                        int(lid) for lid, v in evict_result.items() if int(v) > 0
                    ]
                    self._update_cost_model(
                        op="evict", elapsed_ms=evict_ms, nbytes=evicted_bytes
                    )
                    zero_byte_evict_lists = [
                        int(lid) for lid in evict_now if int(evict_result.get(int(lid), 0)) <= 0
                    ]
                    self._record({
                        "event": "stable_swap_evict",
                        "policy": self._policy,
                        "plan_id": plan_id,
                        "requested_lists": len(evict_ids),
                        "attempted_evict_lists": len(evict_now),
                        "evicted_lists": evict_success_lists,
                        "evicted_lists_success": evict_success_lists,
                        "evicted_bytes": evicted_bytes,
                        "zero_byte_evict_count": len(zero_byte_evict_lists),
                        "zero_byte_evict_lists": zero_byte_evict_lists,
                        "total_ms": evict_ms,
                    })
                except Exception as exc:
                    evict_error = str(exc)
                    evict_ms = 0.0

            if zero_byte_evict_lists:
                failure_ts = time.monotonic()
                for lid in zero_byte_evict_lists:
                    self._zero_byte_evict_ts[int(lid)] = failure_ts

            if evict_error:
                load_ms = 0.0
            elif evict_now and evicted_bytes <= 0:
                round_skip_reason = "zero_byte_evict"
            else:
                try:
                    load_start = time.monotonic()
                    load_result = self._engine.load_lists(load_now, source="stable_swap")
                    load_ms = (time.monotonic() - load_start) * 1000.0
                    loaded_bytes = int(sum(int(v) for v in load_result.values()))
                    load_success_lists = sum(1 for v in load_result.values() if int(v) > 0)
                    loaded_success_ids = [
                        int(lid) for lid, v in load_result.items() if int(v) > 0
                    ]
                    self._update_cost_model(
                        op="load", elapsed_ms=load_ms, nbytes=loaded_bytes
                    )
                    zero_byte_load_lists = [
                        int(lid) for lid in load_now if int(load_result.get(int(lid), 0)) <= 0
                    ]
                    existing_ids = {int(lid) for lid in meta.get("existing_hole_load_ids", []) or []}
                    evict_required_ids = {int(lid) for lid in meta.get("evict_required_load_ids", []) or []}
                    existing_hole_loaded_bytes = sum(
                        int(v) for lid, v in load_result.items() if int(lid) in existing_ids
                    )
                    evict_required_loaded_bytes = sum(
                        int(v) for lid, v in load_result.items() if int(lid) in evict_required_ids
                    )
                    self._record({
                        "event": "stable_swap_load",
                        "policy": self._policy,
                        "plan_id": plan_id,
                        "requested_lists": len(load_ids),
                        "attempted_load_lists": len(load_now),
                        "loaded_lists": load_success_lists,
                        "loaded_lists_success": load_success_lists,
                        "loaded_bytes": loaded_bytes,
                        "existing_hole_loaded_bytes": int(existing_hole_loaded_bytes),
                        "evict_required_loaded_bytes": int(evict_required_loaded_bytes),
                        "zero_byte_load_count": len(zero_byte_load_lists),
                        "zero_byte_load_lists": zero_byte_load_lists,
                        "total_ms": load_ms,
                    })
                except Exception as exc:
                    load_error = str(exc)
                    for lid in load_now:
                        self._load_error_ts[int(lid)] = time.monotonic()
                    load_ms = 0.0
            if zero_byte_load_lists:
                failure_ts = time.monotonic()
                for lid in zero_byte_load_lists:
                    self._zero_byte_load_ts[int(lid)] = failure_ts
            if not load_error and loaded_bytes <= 0 and load_now and not round_skip_reason:
                round_skip_reason = "zero_byte_load"

        now = time.monotonic()
        migrated_bytes = int(evicted_bytes) + int(loaded_bytes)
        with self._cache_lock:
            if migrated_bytes > 0:
                self._record_migration_locked(
                    now,
                    migrated_bytes,
                    len(evicted_success_ids) + len(loaded_success_ids),
                )
                if bool(meta.get("bootstrap", False)):
                    self._bootstrap_migrated_bytes += int(migrated_bytes)
            if bool(meta.get("bootstrap", False)):
                self._bootstrap_batches += 1
            for lid in evicted_success_ids:
                self._last_swap_ts[int(lid)] = now
                self._last_evicted_ts[int(lid)] = now
            for lid in loaded_success_ids:
                self._last_swap_ts[int(lid)] = now
                self._last_loaded_ts[int(lid)] = now
            remaining_bytes, remaining_rounds, used_bytes = self._migration_budget_locked(now)
        round_event = {
            "event": "stable_swap_round",
            **meta,
            "lock_wait_ms": lock_wait_ms,
            "validate_ms": validate_ms,
            "execute_ms": evict_ms + load_ms,
            "evict_ms": evict_ms,
            "load_ms": load_ms,
            "attempted_evict_lists": len(evict_now),
            "evicted_lists_success": evict_success_lists,
            "zero_byte_evict_count": len(zero_byte_evict_lists),
            "zero_byte_evict_lists": zero_byte_evict_lists,
            "attempted_load_lists": len(load_now) if (not evict_now or evicted_bytes > 0) else 0,
            "loaded_lists_success": load_success_lists,
            "zero_byte_load_count": len(zero_byte_load_lists),
            "zero_byte_load_lists": zero_byte_load_lists,
            "evicted_bytes": evicted_bytes,
            "loaded_bytes": loaded_bytes,
            "existing_hole_loaded_bytes": int(existing_hole_loaded_bytes),
            "evict_required_loaded_bytes": int(evict_required_loaded_bytes),
            "migration_budget_remaining_bytes": int(remaining_bytes),
            "rounds_budget_remaining": int(remaining_rounds),
            "migration_budget_used_bytes": int(used_bytes),
            "churn_rate_bytes_per_min": int(used_bytes),
            "churn_rate_lists_per_min": int(
                sum(int(item[2]) for item in self._migration_history)
            ),
            "load_ms_per_mb": float(self._load_ms_per_mb),
            "evict_ms_per_mb": float(self._evict_ms_per_mb),
            "evict_error": evict_error,
            "load_error": load_error,
            "total_ms": (time.monotonic() - round_start) * 1000.0,
        }
        if round_skip_reason:
            round_event["skip_reason"] = round_skip_reason
        if loaded_bytes > 0:
            self._clear_success_backoff()
            self._clear_pending_plan(plan_id)
        elif round_skip_reason or evict_error or load_error:
            self._clear_pending_plan(plan_id)
        self._record(round_event)

    def _round(self, *, trigger: str = "idle_fallback", window: Optional[Dict[str, Any]] = None) -> None:
        self._execute_ready_plan(trigger=trigger, window=window)

    def _loop(self) -> None:
        idle_timeout = max(self._IDLE_FALLBACK_MIN_S, self._interval_s)
        while not self._stop.is_set():
            try:
                signaled = self._window_event.wait(timeout=idle_timeout)
                if self._stop.is_set():
                    break
                if signaled:
                    self._window_event.clear()
                    window = self._pop_window()
                    if window is None:
                        self._prepare_plan(trigger="hot_probe")
                        continue
                    created = float(window.get("created_ts", time.monotonic()))
                    window["window_age_ms"] = max(0.0, (time.monotonic() - created) * 1000.0)
                    self._record({
                        "event": "stable_swap_window",
                        "policy": self._policy,
                        **{k: v for k, v in window.items() if k != "created_ts"},
                    })
                    self._round(trigger="batch_tail", window=window)
                else:
                    self._prepare_plan(trigger="idle_fallback")
            except Exception as exc:
                self._record({
                    "event": "stable_swap_round",
                    "policy": self._policy,
                    "skip_reason": "exception",
                    "error": str(exc),
                })


class FaissEngine(BaseEngine):
    r"""Dense retriever based on pre-built faiss index."""

    def __init__(self, config: FaissEnginConfig):
        if bool(getattr(config, "gpu_enabled", False)) and bool(
            getattr(config, "use_rwlock", False)
        ):
            logger.warning(
                "use_rwlock=True is unsafe with shared GPU StandardGpuResources; "
                "forcing exclusive search lock to preserve temporary-memory "
                "stack ordering"
            )
            config.use_rwlock = False
        super().__init__(config)
        if config.retrieval_model_path is None:
            raise EngineError("retrieval_model_path must be provided in engine_config")
        self.retrieval_method = config.retrieval_method
        self.topk = config.retrieval_topk
        # TODO: Handle different retrieval top-k

        self.batch_size = config.retrieval_batch_size
        self.return_embedding = config.return_embedding
        self.index_path = config.index_path
        self.corpus_path = config.corpus_path

        self.index = faiss.read_index(self.index_path)
        # Keep a reference to the original CPU index when we later build a GPU
        # view, as CpuOffload uses external CPU backing.
        self._cpu_index = self.index
        self._gpu_resources = None
        self._gpu_device_ids = []
        # NOTE: Pool chunk size in bytes, queried from C++ after pool
        # initialization. Used as the single source of truth for chunk-aligned
        # calculations instead of hard-coding 64 MiB. Falls back to
        # _DEFAULT_CHUNK_SIZE_BYTES (64 MiB = kDefaultMinChunkSize) when the pool
        # hasn't been created yet (e.g., during _compute_auto_pool_size).
        self._pool_chunk_size_bytes: int = 0
        # Multi-GPU IVF list partition info (populated by _maybe_build_gpu_index)
        self._list_ids_per_shard: List[List[int]] = []  # Owned lists per shard
        self._list_to_shard: List[int] = []  # Mapping list_id -> shard_id
        # NOTE: MUB T-1b: Single source of truth for expand upper
        # bound. Populated in _maybe_build_gpu_index after device enumeration
        # so that auto-reserve (setDeviceMemoryReservation) and the publish
        # path (_publish_expand_upper_bound, added in T-2) share the exact
        # same per-device values (INV-MUB-9). Keyed by physical device_id,
        # value in bytes (elastic-only, no reservedBytes_/pinned, no VRAM cap).
        self._cached_mub_per_device: Dict[int, int] = {}

        # NOTE: PIN T-5: per-device accounting for oversized IVF
        # lists that were attempted at startup. Populated by _chunk_aware_load
        # when pin_oversized_ivf_lists is enabled (T-7 config default True).
        # Keyed by physical device_id, value is a dict with:
        #   - "pinned_ids": List[int]   — successfully pinned (on GPU via
        #                                  AllocType::PinnedIVFOversized)
        #   - "pinned_bytes": int       — sum of their GPU-interleaved sizes
        #   - "unpinned_ids": List[int] — pin failed (likely VRAM OOM); these
        #                                  fall back to current gpu_miss_policy
        #   - "unpinned_bytes": int     — sum of their estimated GPU sizes
        # Consumed by:
        #   - MUB Layer 2 (for pinned_bytes tracking in SHM fixed_size)
        #   - T-9 eviction policy (merge pinned_ids into `protected` set)
        #   - T-10 _print_initialization_stats (log `K pinned (X.XX GB)` line)
        # Cleared only on engine rebuild; reinit() re-publishes but does NOT
        # re-pin (INV-PIN-5: pin is a mutation-only operation).
        self._pinned_oversized_per_device: Dict[int, Dict[str, Any]] = {}
        self._gpu_list_source_lock = threading.Lock()
        self._gpu_list_source: Dict[int, str] = {}
        self._session_probe_history_lock = threading.Lock()
        self._session_probe_history: Dict[str, set] = defaultdict(set)
        self._list_seen_sessions: Dict[int, set] = defaultdict(set)
        self._stable_swap_worker: Optional[_StableSwapWorker] = None

        # NOTE: PIN T-7: cache config toggle for pin-oversized
        # feature. Read once here so `_chunk_aware_load` (T-5) can gate on
        # `self._pin_oversized_enabled` without re-accessing config each
        # startup call. Default True matches the dataclass default
        # (`FaissEnginConfig.pin_oversized_ivf_lists = True`). Use getattr
        # to tolerate legacy config instances that pre-date T-7.
        self._pin_oversized_enabled: bool = bool(
            getattr(config, "pin_oversized_ivf_lists", True)
        )

        self.corpus = load_corpus(self.corpus_path)

        # Resolve Embedder placement BEFORE building GPU index so that the
        # auto pool-size calculation can reserve memory for the Embedder.
        device_str, tp_size, emb_devices = FaissEngine._resolve_embedding_placement(config)
        self._embedding_device = device_str
        self._embedding_devices = emb_devices
        self._embedding_tp_size = tp_size
        logger.info(
            "Embedder placement: device=%s, tp_size=%d, devices=%s",
            device_str, tp_size, emb_devices,
        )

        # Optionally move index to GPU(s) before initializing policies.
        # Auto pool size reserves memory for the Embedder on shared GPUs.
        self._maybe_build_gpu_index(config)

        # T-2: publish per-device MUB to C++ pool (clamp) and MemInfo SHM
        # (observability) once GPU resources exist. No-op when gpu_enabled
        # is False or _maybe_build_gpu_index early-returned without caching.
        self._publish_expand_upper_bound()

        # NOTE: When tp_size >= 2, force HF AutoModel backend
        # because STEncoder does not support model parallelism.
        use_st = config.use_sentence_transformer and tp_size < 2
        if use_st:
            self.encoder = STEncoder(
                model_name=self.retrieval_method,
                model_path=config.retrieval_model_path,
                max_length=config.retrieval_query_max_length,
                use_fp16=config.retrieval_use_fp16,
                device=device_str,
            )
        else:
            if config.use_sentence_transformer and tp_size >= 2:
                logger.info(
                    "tp_size=%d >= 2: switching from SentenceTransformer to "
                    "HF AutoModel backend (Encoder) for model parallelism support.",
                    tp_size,
                )
            self.encoder = Encoder(
                model_name=self.retrieval_method,
                model_path=config.retrieval_model_path,
                pooling_method=config.retrieval_pooling_method,
                max_length=config.retrieval_query_max_length,
                use_fp16=config.retrieval_use_fp16,
                device=device_str,
                tp_size=tp_size,
                devices=emb_devices,
            )
        self.reinit(config)

        if getattr(config, "async_enabled", False):
            scheduler = getattr(config, "async_scheduler", None)
            if scheduler is None:
                # Select scheduler implementation based on config.async_scheduler_type
                # CPU-only default: cap at 8 to avoid CPU thread contention from
                # large batches (no GPU parallelism to absorb wide search batches).
                if config.async_max_batch_size is not None:
                    max_batch_size = config.async_max_batch_size
                elif not bool(getattr(config, "gpu_enabled", False)):
                    max_batch_size = 8
                else:
                    max_batch_size = self.batch_size
                max_wait_ms = getattr(config, "async_max_wait_ms", 0)
                step_interval_ms = getattr(config, "async_step_interval_ms", 0)
                scheduler_type = str(
                    getattr(config, "async_scheduler_type", "fifo")
                ).strip().lower()

                if scheduler_type == "fifo":
                    scheduler = FifoScheduler(
                        max_batch_size=max_batch_size,
                        max_wait_ms=max_wait_ms,
                        step_interval_ms=step_interval_ms,
                    )
                elif scheduler_type == "round_robin":
                    scheduler = RoundRobinScheduler(
                        max_batch_size=max_batch_size,
                        max_wait_ms=max_wait_ms,
                        step_interval_ms=step_interval_ms,
                    )
                elif scheduler_type == "priority":
                    from .scheduler import PriorityScheduler  # local import to avoid cycle

                    params = getattr(config, "async_scheduler_params", {}) or {}
                    source_priorities = params.get("source_priorities")
                    default_priority = params.get("default_priority", 0)
                    scheduler = PriorityScheduler(
                        max_batch_size=max_batch_size,
                        max_wait_ms=max_wait_ms,
                        step_interval_ms=step_interval_ms,
                        source_priorities=source_priorities,
                        default_priority=default_priority,
                    )
                elif scheduler_type in ("session_fair", "session_fair_static", "session_fair_legacy"):
                    from .scheduler import SessionFairScheduler  # local import

                    params = getattr(config, "async_scheduler_params", {}) or {}
                    scheduler = SessionFairScheduler(
                        max_batch_size=max_batch_size,
                        max_wait_ms=max_wait_ms,
                        step_interval_ms=step_interval_ms,
                        alpha=float(params.get("alpha", 1.0)),
                        beta=float(params.get("beta", 2.0)),
                        gamma=float(params.get("gamma", 0.5)),
                        starvation_threshold_s=float(
                            params.get("starvation_threshold_s", 0.2)
                        ),
                        starvation_scale_s=(
                            float(params["starvation_scale_s"])
                            if params.get("starvation_scale_s") is not None
                            else None
                        ),
                        starvation_cap=int(params.get("starvation_cap", 10)),
                        idle_session_timeout_s=float(
                            params.get("idle_session_timeout_s", 300.0)
                        ),
                        hint_nprobe=int(params.get("hint_nprobe", 4)),
                        max_sessions_per_batch=int(
                            params.get("max_sessions_per_batch", 0)
                        ),
                        resident_affinity_weight=float(
                            params.get("resident_affinity_weight", 1.0)
                        ),
                        batch_overlap_weight=float(
                            params.get("batch_overlap_weight", 0.05)
                        ),
                        agent_locality_weight=float(
                            params.get("agent_locality_weight", 2.0)
                        ),
                        fairness_weight=float(params.get("fairness_weight", 0.001)),
                    )
                elif scheduler_type == "dynamic_session_fair_v1":
                    from .scheduler import DynamicSessionFairSchedulerV1  # local import

                    params = getattr(config, "async_scheduler_params", {}) or {}
                    min_batch_size = int(params.get("min_batch_size", max_batch_size))
                    dynamic_max_batch_size = int(
                        params.get(
                            "max_dynamic_batch_size",
                            params.get("dynamic_max_batch_size", max_batch_size),
                        )
                    )
                    scheduler = DynamicSessionFairSchedulerV1(
                        max_batch_size=dynamic_max_batch_size,
                        min_batch_size=min_batch_size,
                        max_wait_ms=max_wait_ms,
                        step_interval_ms=step_interval_ms,
                        alpha=float(params.get("alpha", 1.0)),
                        beta=float(params.get("beta", 2.0)),
                        gamma=float(params.get("gamma", 0.5)),
                        starvation_threshold_s=float(
                            params.get("starvation_threshold_s", 0.2)
                        ),
                        starvation_scale_s=(
                            float(params["starvation_scale_s"])
                            if params.get("starvation_scale_s") is not None
                            else None
                        ),
                        starvation_cap=int(params.get("starvation_cap", 10)),
                        idle_session_timeout_s=float(
                            params.get("idle_session_timeout_s", 300.0)
                        ),
                        hint_nprobe=int(params.get("hint_nprobe", 4)),
                        max_sessions_per_batch=int(
                            params.get("max_sessions_per_batch", 0)
                        ),
                        target_clear_time_s=float(
                            params.get("target_clear_time_s", 10.0)
                        ),
                        scale_up_step=int(params.get("scale_up_step", 8)),
                        scale_down_factor=float(
                            params.get("scale_down_factor", 0.75)
                        ),
                        backlog_high_ratio=float(
                            params.get("backlog_high_ratio", 1.25)
                        ),
                        backlog_low_ratio=float(
                            params.get("backlog_low_ratio", 0.25)
                        ),
                        latency_guard_s=float(params.get("latency_guard_s", 5.0)),
                        adjust_interval_batches=int(
                            params.get("adjust_interval_batches", 2)
                        ),
                        latency_ewma_alpha=float(
                            params.get("latency_ewma_alpha", 0.3)
                        ),
                        arrival_ewma_alpha=float(
                            params.get("arrival_ewma_alpha", 0.2)
                        ),
                        session_cap_fraction=float(
                            params.get("session_cap_fraction", 1.0)
                        ),
                        min_sessions_per_batch=int(
                            params.get("min_sessions_per_batch", 8)
                        ),
                        resident_affinity_weight=float(
                            params.get("resident_affinity_weight", 1.0)
                        ),
                        batch_overlap_weight=float(
                            params.get("batch_overlap_weight", 0.05)
                        ),
                        agent_locality_weight=float(
                            params.get("agent_locality_weight", 2.0)
                        ),
                        fairness_weight=float(params.get("fairness_weight", 0.001)),
                    )
                else:
                    raise EngineError(
                        f"unsupported async_scheduler_type: {scheduler_type!r}"
                    )

            if not isinstance(scheduler, BaseScheduler):
                raise EngineError("async_scheduler must be a BaseScheduler instance")
            # NOTE: Create ServingInfo SHM writer before enabling async.
            # Uses -1 for CPU-only mode to distinguish from GPU device IDs (>= 0).
            # This ensures CPU-only instances create separate SHM paths like
            # /dev/shm/faiss_serving_info_-1 instead of colliding with GPU 0.
            gpu_enabled = getattr(config, "gpu_enabled", False)
            if gpu_enabled and getattr(config, "gpu_devices", None):
                serving_device = int(config.gpu_devices[0])
            else:
                serving_device = -1  # CPU-only mode
            self._serving_writer = _ServingStatsWriter(device_id=serving_device)
            # NOTE: Optionally create per-request trace logger.
            trace_logger = None
            if getattr(config, "async_trace_enabled", False):
                trace_logger = _RequestTraceLogger(
                    output_dir=getattr(config, "async_trace_output_dir", None),
                    basename=getattr(config, "async_trace_basename", None),
                    buffer_size=getattr(config, "async_trace_buffer_size", 4096),
                    flush_interval_s=getattr(
                        config, "async_trace_flush_interval_s", 1.0
                    ),
                )
                trace_logger.start()
                # NOTE: B1: per-request enrichment buffer is
                # gated on the same flag as the trace logger (INV-ENR-7).
                # Registered as the process-wide buffer so gpu_wrappers
                # swap events can flow into it (B2 wires the call).
                from .request_enrichment import (
                    RequestEnrichmentBuffer,
                    set_global_buffer,
                )
                self._enrichment_buffer = RequestEnrichmentBuffer()
                set_global_buffer(self._enrichment_buffer)
            schedule_logger = None
            if getattr(config, "schedule_profile_enabled", False):
                schedule_logger = _ScheduleProfileLogger(
                    output_path=getattr(config, "schedule_profile_log_path", None),
                    buffer_size=getattr(config, "schedule_profile_buffer_size", 4096),
                    flush_interval_s=float(
                        getattr(config, "schedule_profile_flush_interval_s", 1.0)
                    ),
                )
                schedule_logger.start()
                self._schedule_profile_logger = schedule_logger
                self._flush_pending_schedule_profile_events()
                try:
                    from .. import gpu_wrappers as _gpu_wrappers
                    if hasattr(_gpu_wrappers, "set_profile_swap_event_hook"):
                        _gpu_wrappers.set_profile_swap_event_hook(
                            self._on_profile_swap_event
                        )
                except Exception as exc:
                    logger.debug("schedule profile swap hook skipped: %s", exc)
            self.enable_async(
                scheduler=scheduler,
                max_queue_size=getattr(config, "async_queue_size", 1024),
                idle_sleep_s=getattr(config, "async_idle_sleep_s", 0.01),
                serving_writer=self._serving_writer,
                trace_logger=trace_logger,
                schedule_logger=schedule_logger,
            )

        # NOTE: Engine observability sampler. Created after the
        # async controller so cluster_stats / get_evicted_lists are ready.
        # Read-only — never mutates engine state. JSONL files are written
        # under ``observability_output_dir``.
        self._obs_logger = None
        if getattr(config, "observability_enabled", False):
            try:
                from .observability import EngineObservabilityLogger
                self._obs_logger = EngineObservabilityLogger(
                    engine=self,
                    output_dir=getattr(config, "observability_output_dir", None),
                    interval_s=float(
                        getattr(config, "observability_interval_s", 5.0)
                    ),
                    basename=getattr(config, "observability_basename", None),
                    idle_pause_s=float(
                        getattr(config, "observability_idle_pause_s", 5.0)
                    ),
                )
                self._obs_logger.start()
            except Exception as exc:
                logger.warning(
                    "Failed to start EngineObservabilityLogger: %s", exc,
                )
                self._obs_logger = None

        if bool(getattr(config, "stable_swap_enabled", False)):
            if not getattr(self, "_gpu_eviction_supported", False):
                logger.warning(
                    "stable swap requested but GPU eviction is unavailable; disabled"
                )
            else:
                try:
                    self._stable_swap_worker = _StableSwapWorker(self, config)
                    self._stable_swap_worker.start()
                    logger.info(
                        "StableSwap worker started: policy=%s interval_ms=%s",
                        getattr(config, "stable_swap_policy", "latency_gain_v1"),
                        getattr(config, "stable_swap_interval_ms", 1000),
                    )
                except Exception as exc:
                    logger.warning("Failed to start StableSwap worker: %s", exc)
                    self._stable_swap_worker = None

        # Register IPC artifact cleanup for process shutdown.
        # This handles SIGTERM, uncaught exceptions, and normal exit.
        # C++ destructors clean up SHM; this is a safety net + socket cleanup.
        self._ipc_cleanup_registered = False
        self._socket_server = None

        # NOTE: Start the FaissSocketServer so external admin
        # clients (faissctl, InfUMA FaissConnector) can send evict / load /
        # rebalance / compact commands. Independent of the HTTP FastAPI
        # surface; the HTTP route set and the socket command set overlap on
        # purpose so each client can pick the channel they prefer.
        if getattr(config, "socket_server_enabled", True):
            try:
                from .faiss_socket_server import FaissSocketServer
                self._socket_server = FaissSocketServer(
                    engine=self,
                    component_name=getattr(config, "socket_component_name", "faiss-engine"),
                    socket_dir=getattr(config, "socket_dir", "/tmp/infuma"),
                )
                self._socket_server.start()
                logger.info(
                    "FaissSocketServer started at %s",
                    self._socket_server.socket_path,
                )
            except Exception as exc:
                logger.warning("Failed to start FaissSocketServer: %s", exc)
                self._socket_server = None

        self._register_ipc_cleanup(config)

    def _register_ipc_cleanup(self, config: FaissEnginConfig) -> None:
        """Register process-exit handlers to clean up IPC artifacts.

        Cleans up:
        - /dev/shm/faiss_gpu_pool_ctrl_{device}     (C++ also does this, GPU mode only)
        - /dev/shm/faiss_gpu_pool_meminfo_{device}   (C++ also does this, GPU mode only)
        - /dev/shm/faiss_serving_info_{device}        (Python _ServingStatsWriter)
        - Unix socket file (FaissSocketServer)

        C++ destructors handle SHM cleanup on normal exit, but may not run
        on SIGTERM. This Python-side handler acts as a safety net.
        """
        if self._ipc_cleanup_registered:
            return

        # NOTE: In CPU-only mode (gpu_enabled=False), only clean up
        # ServingInfo SHM (device_id=-1) and socket. GPU pool SHM segments don't exist.
        gpu_enabled = getattr(config, "gpu_enabled", False)
        if gpu_enabled:
            devices = getattr(config, "gpu_devices", None) or [0]
        else:
            devices = [-1]  # CPU-only mode uses device_id=-1 for ServingInfo

        def _cleanup():
            # SHM segments - skip GPU pool paths in CPU-only mode
            for dev in devices:
                shm_paths = []
                if gpu_enabled:
                    shm_paths.extend([
                        f"/dev/shm/faiss_gpu_pool_ctrl_{dev}",
                        f"/dev/shm/faiss_gpu_pool_meminfo_{dev}",
                    ])
                shm_paths.append(f"/dev/shm/faiss_serving_info_{dev}")
                for pattern in shm_paths:
                    try:
                        if os.path.exists(pattern):
                            os.unlink(pattern)
                    except OSError:
                        pass

            # Socket server
            if self._socket_server is not None:
                try:
                    self._socket_server.stop()
                except Exception:
                    pass

            # ServingInfo writer
            if self._serving_writer is not None:
                try:
                    self._serving_writer.close()
                except Exception:
                    pass

            # Observability sampler
            if getattr(self, "_obs_logger", None) is not None:
                try:
                    self._obs_logger.shutdown()
                except Exception:
                    pass

            if getattr(self, "_stable_swap_worker", None) is not None:
                try:
                    self._stable_swap_worker.shutdown()
                except Exception:
                    pass

            if getattr(self, "_schedule_profile_logger", None) is not None:
                try:
                    self._schedule_profile_logger.shutdown()
                except Exception:
                    pass
                try:
                    from .. import gpu_wrappers as _gpu_wrappers
                    if hasattr(_gpu_wrappers, "set_profile_swap_event_hook"):
                        _gpu_wrappers.set_profile_swap_event_hook(None)
                except Exception:
                    pass

        # Register with atexit (fires on normal exit and sys.exit)
        atexit.register(_cleanup)

        # Also register a SIGTERM handler so cleanup runs on `kill <pid>`
        prev_handler = signal.getsignal(signal.SIGTERM)

        def _sigterm_handler(signum, frame):
            _cleanup()
            # Chain to previous handler or default behavior
            if callable(prev_handler) and prev_handler not in (
                signal.SIG_DFL, signal.SIG_IGN
            ):
                prev_handler(signum, frame)
            else:
                sys.exit(128 + signum)

        try:
            signal.signal(signal.SIGTERM, _sigterm_handler)
        except (OSError, ValueError):
            # signal.signal can only be called from the main thread
            pass

        self._ipc_cleanup_registered = True

    # NOTE: Default chunk size, matching C++ kDefaultMinChunkSize.
    # Used as fallback when the pool hasn't been created yet. After pool init,
    # _get_pool_chunk_size() queries the actual value from C++ and caches it.
    _DEFAULT_CHUNK_SIZE_BYTES = 64 * 1024 * 1024

    def _get_pool_chunk_size(self) -> int:
        """Return the GPU pool chunk size in bytes, using C++ as source of truth.

        After pool initialization, queries ``chunkSizeBytes`` from
        ``StandardGpuResources.getPreallocPoolStatsForDevice()`` and caches
        the result. Before pool init, returns ``_DEFAULT_CHUNK_SIZE_BYTES``
        (64 MiB), matching C++ ``kDefaultMinChunkSize``.
        """
        cached = int(getattr(self, "_pool_chunk_size_bytes", 0) or 0)
        if cached > 0:
            return cached

        config = getattr(self, "config", None)
        configured = int(
            getattr(config, "gpu_pool_chunk_size_bytes", 0) or 0
        ) if config is not None else 0
        if configured > 0:
            self._pool_chunk_size_bytes = configured
            return configured

        # Try to query from C++ via the first available GPU resource
        resources = getattr(self, "_gpu_resources", None) or []
        devices = getattr(self, "_gpu_device_ids", None) or []
        if resources and devices:
            for res, dev in zip(resources, devices):
                if res is None:
                    continue
                try:
                    if hasattr(res, 'getPreallocPoolStatsForDevice'):
                        stats = res.getPreallocPoolStatsForDevice(int(dev))
                        if stats.chunkSizeBytes > 0:
                            self._pool_chunk_size_bytes = int(stats.chunkSizeBytes)
                            logger.debug(
                                "_get_pool_chunk_size: queried from C++ pool: "
                                "%d bytes (%.0f MiB)",
                                self._pool_chunk_size_bytes,
                                self._pool_chunk_size_bytes / (1024 ** 2),
                            )
                            return self._pool_chunk_size_bytes
                except Exception:
                    pass

        # Fallback: pool not yet initialized, use default
        logger.debug(
            "_get_pool_chunk_size: pool not initialized, using default %d bytes",
            self._DEFAULT_CHUNK_SIZE_BYTES,
        )
        return self._DEFAULT_CHUNK_SIZE_BYTES

    @staticmethod
    def _estimate_temp_mem_bytes(device_id: int) -> int:
        """Proportional temp memory estimate matching C++ getDefaultTempMemForGPU.

        Formula: min(1.5 GiB, max(128 MiB, totalVRAM * 5%))
        Replaces old 3-tier logic (512 MiB / 1 GiB / 1.5 GiB) that wasted
        Reserved Memory on small GPUs.
        """
        import torch
        total = torch.cuda.get_device_properties(device_id).total_memory
        proportional = int(total * 0.05)
        return min(1536 * 1024**2, max(128 * 1024**2, proportional))

    @staticmethod
    def _estimate_encoder_mem_bytes(model_path: str, use_fp16: bool = False) -> int:
        """Estimate the Embedder model's GPU memory footprint.

        Based on the total size of safetensors / bin files in the model
        directory.  For fp32 the parameter size doubles; a 1.2× multiplier
        accounts for runtime overhead (activations, gradient buffers, etc.).
        """
        import os
        total = 0
        if os.path.isdir(model_path):
            for f in os.listdir(model_path):
                if f.endswith(('.safetensors', '.bin', '.pt')):
                    total += os.path.getsize(os.path.join(model_path, f))
        multiplier = 1.0 if use_fp16 else 2.0
        return int(total * multiplier * 1.2)

    @staticmethod
    def _estimate_gpu_overhead_bytes(device_id: int) -> int:
        """Estimate fixed GPU overhead (CUDA context + PyTorch allocator cache).

        Conservative estimates:
        - CUDA context: ~1.5 GiB (includes cuBLAS / cuDNN handles)
        - PyTorch allocator cache: ~5 % of total VRAM
        Faiss index structure overhead (quantizer centroids) is computed
        separately by the caller and passed as ``faiss_index_overhead``.
        """
        import torch
        total_mem = torch.cuda.get_device_properties(device_id).total_memory
        return int(1.5 * 1024**3 + total_mem * 0.05)

    @staticmethod
    def _resolve_embedding_placement(
        config: FaissEnginConfig,
    ) -> Tuple[str, int, List[int]]:
        """Determine Embedder GPU placement from config.

        Returns
        -------
        (device_str, tp_size, devices)
            *device_str*: primary device string (e.g. ``"cuda:0"`` or ``"cpu"``)
            *tp_size*: effective tensor-parallelism size
            *devices*: list of GPU device IDs the Embedder will use

        Priority order
        --------------
        1. ``embedding_use_cpu=True`` — always ``("cpu", 1, [])`` (requires
           ``embedding_tp_size==1`` and no ``embedding_device`` / ``embedding_devices``).
        2. No visible CUDA devices — ``("cpu", 1, [])``.
        3. Explicit ``embedding_devices`` / ``embedding_device`` — ``cuda:*`` as given.
        4. Fallback: first ``tp_size`` visible GPUs.
        """
        import torch

        if bool(getattr(config, "embedding_use_cpu", False)):
            explicit_device = getattr(config, "embedding_device", None)
            explicit_devices = getattr(config, "embedding_devices", None)
            if explicit_device is not None or explicit_devices is not None:
                raise EngineError(
                    "embedding_use_cpu=True conflicts with embedding_device / embedding_devices"
                )
            tp_requested = int(getattr(config, "embedding_tp_size", 1) or 1)
            if tp_requested > 1:
                raise EngineError(
                    "embedding_use_cpu=True requires embedding_tp_size=1 "
                    "(CPU embedder does not use tensor parallelism)"
                )
            return ("cpu", 1, [])

        num_visible = torch.cuda.device_count()

        if num_visible == 0:
            return ("cpu", 1, [])

        tp_size = getattr(config, "embedding_tp_size", 1)
        explicit_device = getattr(config, "embedding_device", None)
        explicit_devices = getattr(config, "embedding_devices", None)

        if explicit_devices is not None:
            devices = list(explicit_devices)
            tp_size = max(tp_size, len(devices))
        elif explicit_device is not None:
            devices = [int(explicit_device)]
        else:
            # No explicit placement: simple fallback to first ``tp_size`` GPUs
            devices = list(range(min(tp_size, num_visible)))

        device_str = f"cuda:{devices[0]}"
        return (device_str, tp_size, devices)

    @staticmethod
    def _simulate_bfd_chunk_count(
        sized_lists: List[Tuple[int, int]],
        chunk_size: int,
    ) -> int:
        # NOTE: MUB Layer 1. Fresh-load bin-packing simulator that
        # mirrors _chunk_aware_load + C++ PreallocMemoryPool::allocateLocked
        # best-fit semantics. Used by _compute_per_device_ivf_footprint_bytes
        # to produce Max-Useful-Budget (INV-MUB-14).
        #
        # Algorithm:
        #   1. Drop oversized lists (gpu_size > chunk_size) — they can never
        #      reside on GPU, matching _chunk_aware_load:3680-3700 behavior.
        #   2. Sort remaining by size descending (BFD ordering, matching
        #      _chunk_aware_load:3699).
        #   3. For each list, Best Fit into existing bins (pick bin with
        #      smallest remaining capacity that still fits). Open a new bin
        #      when none fits. This matches the C++ allocator's best-fit on
        #      freeBlocks; for fresh-load state each bin is a single
        #      contiguous free block so bin.remaining is exact.
        #
        # Complexity: O(N^2). N = loadable list count, typically <= 10^4.
        # Only called at mutation points (INV-MUB-5), not in hot paths.
        if chunk_size <= 0:
            return 0
        loadable = sorted(
            ((lid, sz) for lid, sz in sized_lists if 0 < sz <= chunk_size),
            key=lambda x: x[1],
            reverse=True,
        )
        bins_remaining: List[int] = []
        for _, sz in loadable:
            best_idx = -1
            best_remain = chunk_size + 1
            for i, remain in enumerate(bins_remaining):
                if sz <= remain < best_remain:
                    best_idx = i
                    best_remain = remain
            if best_idx >= 0:
                bins_remaining[best_idx] -= sz
            else:
                bins_remaining.append(chunk_size - sz)
        return len(bins_remaining)

    @staticmethod
    def _compute_per_device_ivf_footprint_bytes(
        cpu_index,
        chunk_size: int,
        temp_mem: int,
        list_ids_per_shard: Optional[List[List[int]]] = None,
        num_gpus: int = 1,
        shard_type: int = 5,
        pinned_bytes_per_device: Optional[List[int]] = None,
    ) -> List[int]:
        # NOTE: Budget semantic unification (2025-05):
        # Per-device IVF footprint via BFD bin-packing. Returns the elastic
        # Max-Useful-Budget (pool-only, does NOT include temp_mem or pinned):
        #   footprint[i] = bfd_chunk_count(owned_lists[i], chunk_size)
        #                  * chunk_size
        # temp_mem, pinned oversized lists, and persistent non-IVF device data
        # are tracked in SHM fixed_size, not subject to budget rebalancing.
        #
        # Two invariants separate this from _compute_auto_pool_size:
        #   INV-MUB-11: no VRAM cap applied (_cap_pool is NOT called here).
        #               VRAM clipping is a reservation-policy concern, not
        #               a logical-upper-bound concern.
        #   INV-MUB-14: uses BFD simulation, not the naive ceil(sum/chunk)
        #               lower bound. Matches _chunk_aware_load semantics.
        #
        # temp_mem is kept as a parameter for the _cap_pool VRAM-cap calculation
        # inside _compute_auto_pool_size (which calls this function), but is NOT
        # added to the returned footprint values.
        #
        # Fallback (non-IVF index): use naive formula from total ntotal, since
        # per-list sizes are unknown.
        #
        # CST-1: assumes homogeneous GPUs — temp_mem is applied uniformly to
        # every device. For heterogeneous GPU support, split temp_mem per
        # device.
        if not hasattr(cpu_index, "nlist") or not hasattr(cpu_index, "invlists"):
            per_gpu_vecs = (cpu_index.ntotal + num_gpus - 1) // num_gpus
            ivf_bytes = per_gpu_vecs * (cpu_index.d * 4 + 8)
            ivf_pool = ((ivf_bytes + chunk_size - 1) // chunk_size) * chunk_size
            return [ivf_pool for _ in range(num_gpus)]

        if cpu_index.ntotal == 0:
            return [0 for _ in range(num_gpus)]

        invlists = cpu_index.invlists
        dim = int(cpu_index.d)
        nlist = int(cpu_index.nlist)
        warp_size = 32
        id_bytes = 8

        def _gpu_size(num_vecs: int) -> int:
            if num_vecs == 0:
                return 0
            data_bytes = (
                ((num_vecs + warp_size - 1) // warp_size) * warp_size * dim * 4
            )
            return data_bytes + num_vecs * id_bytes

        list_gpu_bytes = [
            _gpu_size(int(invlists.list_size(int(lid)))) for lid in range(nlist)
        ]

        # Shard partition (same logic as _compute_auto_pool_size for
        # back-compat; callers that already know the partition should pass
        # list_ids_per_shard explicitly).
        if list_ids_per_shard is None:
            if num_gpus == 1:
                list_ids_per_shard = [list(range(nlist))]
            elif shard_type == 4:
                list_ids_per_shard = [
                    list(range(s * nlist // num_gpus, (s + 1) * nlist // num_gpus))
                    for s in range(num_gpus)
                ]
            elif shard_type == 5:
                sorted_by_size = sorted(
                    range(nlist), key=lambda lid: list_gpu_bytes[lid], reverse=True
                )
                shard_bytes = [0] * num_gpus
                list_ids_per_shard = [[] for _ in range(num_gpus)]
                for lid in sorted_by_size:
                    best = min(range(num_gpus), key=lambda s: shard_bytes[s])
                    list_ids_per_shard[best].append(lid)
                    shard_bytes[best] += list_gpu_bytes[lid]
            else:
                raise ValueError(f"shard_type must be 4 or 5, got {shard_type}")

        result: List[int] = []
        for i, owned in enumerate(list_ids_per_shard):
            sized = [(lid, list_gpu_bytes[lid]) for lid in owned]
            chunk_count = FaissEngine._simulate_bfd_chunk_count(sized, chunk_size)
            # Budget unification: footprint = elastic pool only (no temp/pinned).
            result.append(chunk_count * chunk_size)
        return result

    @staticmethod
    def _compute_auto_pool_size(
        cpu_index,
        device_id: int,
        num_gpus: int = 1,
        shard_type: int = 5,
        return_per_gpu: bool = False,
        embedding_overhead_bytes: int = 0,
        embedding_shared_indices: Optional[List[int]] = None,
        chunk_size_bytes: int = 0,
    ) -> Union[int, List[int]]:
        """Calculate GPU pool size based on actual IVF list sizes.

        Parameters
        ----------
        cpu_index : IndexIVFFlat
            CPU index with invlists info.
        device_id : int
            Reference GPU device for temp_mem estimation.
        num_gpus : int
            Number of GPUs (default: 1).
        shard_type : int
            4=contiguous ranges, 5=bin packing (default).
        return_per_gpu : bool
            If True, return per-GPU pool sizes; if False, return max (uniform allocation).
        embedding_overhead_bytes : int
            Estimated GPU memory the Embedder model will consume on a shared
            GPU.  Only subtracted from GPUs listed in *embedding_shared_indices*.
        embedding_shared_indices : Optional[List[int]]
            Indices (within the devices list) of GPUs that share memory with
            the Embedder.  ``None`` or ``[]`` means no sharing.
        chunk_size_bytes : int
            Pool chunk size in bytes. Used for chunk-aligned size calculation.
            0 = use ``FaissEngine._DEFAULT_CHUNK_SIZE_BYTES`` (64 MiB).

        Returns
        -------
        int or List[int]
            Elastic pool size(s) in bytes, chunk-aligned (does NOT include temp_mem).
        """
        import torch

        chunk_size = chunk_size_bytes if chunk_size_bytes > 0 else FaissEngine._DEFAULT_CHUNK_SIZE_BYTES
        temp_mem = FaissEngine._estimate_temp_mem_bytes(device_id)

        # Fixed GPU overhead (CUDA context + PyTorch allocator cache)
        gpu_overhead = FaissEngine._estimate_gpu_overhead_bytes(device_id)

        # Faiss index structure overhead (quantizer centroids)
        faiss_index_overhead = 0
        if hasattr(cpu_index, 'nlist') and hasattr(cpu_index, 'd'):
            faiss_index_overhead = int(cpu_index.nlist) * int(cpu_index.d) * 4

        # Helper: cap pool by available VRAM after overheads
        total_mem = torch.cuda.get_device_properties(device_id).total_memory

        def _cap_pool(pool_bytes: int, extra_overhead: int = 0) -> int:
            """Clamp pool size so it does not exceed available VRAM."""
            available = total_mem - gpu_overhead - faiss_index_overhead - extra_overhead
            if available < 0:
                logger.warning(
                    "GPU %d: fixed overhead (%d B) exceeds total VRAM (%d B). "
                    "Pool will be empty.",
                    device_id, gpu_overhead + faiss_index_overhead + extra_overhead,
                    total_mem,
                )
                return 0
            capped = min(pool_bytes, max(0, available))
            if capped < pool_bytes:
                logger.info(
                    "GPU %d: auto pool size capped from %d B (%.2f GiB) to "
                    "%d B (%.2f GiB) due to overhead (gpu=%d, faiss_idx=%d, "
                    "embedding=%d bytes)",
                    device_id,
                    pool_bytes, pool_bytes / (1024**3),
                    capped, capped / (1024**3),
                    gpu_overhead, faiss_index_overhead, extra_overhead,
                )
            return capped

        # Fallback for non-IVF indices (elastic pool only, no temp_mem in pool size)
        if not hasattr(cpu_index, "nlist") or not hasattr(cpu_index, "invlists"):
            per_gpu_vecs = (cpu_index.ntotal + num_gpus - 1) // num_gpus
            ivf_bytes = per_gpu_vecs * (cpu_index.d * 4 + 8)
            ivf_pool = ((ivf_bytes + chunk_size - 1) // chunk_size) * chunk_size
            # temp_mem is VRAM overhead (not elastic pool), pass as extra_overhead to _cap_pool
            return _cap_pool(ivf_pool, embedding_overhead_bytes + temp_mem)

        # Empty index (elastic pool = 0, VRAM still needs temp_mem)
        if cpu_index.ntotal == 0:
            return _cap_pool(0, embedding_overhead_bytes + temp_mem)

        # NOTE: IVF branch now delegates footprint calculation to
        # _compute_per_device_ivf_footprint_bytes (MUB Layer 2), which returns
        # elastic-only values (no temp_mem/pinned). VRAM-cap uses temp_mem as
        # fixed overhead (_cap_pool extra_overhead), not elastic pool.
        # The publish path (compute_expand_upper_bound_per_device) skips the
        # cap to preserve the true logical upper bound (INV-MUB-11).
        per_gpu_raw = FaissEngine._compute_per_device_ivf_footprint_bytes(
            cpu_index,
            chunk_size=chunk_size,
            temp_mem=temp_mem,
            num_gpus=num_gpus,
            shard_type=shard_type,
        )

        if num_gpus == 1:
            return _cap_pool(per_gpu_raw[0], embedding_overhead_bytes + temp_mem)

        shared_set = set(embedding_shared_indices or [])
        per_gpu_pool = [
            _cap_pool(
                per_gpu_raw[i],
                (embedding_overhead_bytes + temp_mem) if i in shared_set else temp_mem,
            )
            for i in range(num_gpus)
        ]

        return per_gpu_pool if return_per_gpu else max(per_gpu_pool)

    # NOTE: MUB Layer 4. Public API that returns the per-device
    # elastic Max-Useful-Budget in bytes (pool-only, does NOT include
    # fixed overhead like temp_mem or pinned; excludes VRAM cap).
    #
    # Consumers:
    #   - T-2 _publish_expand_upper_bound -> C++ setExpandUpperBound (clamp)
    #   - _publish_expand_upper_bound -> MemInfo domain_max_size offset 64
    #   - T-1b startup: auto-reserve shares the same computation via
    #     _compute_per_device_ivf_footprint_bytes (single source of truth,
    #     INV-MUB-9).
    #
    # Invariants honored:
    #   INV-MUB-1 : result is elastic-only (pool bytes, no temp_mem/pinned).
    #   INV-MUB-6 : per-device independent; multi-GPU uses existing shard
    #               partition (self._list_ids_per_shard) if available, else
    #               recomputes via bin-packing (shard_type=5).
    #   INV-MUB-11: no VRAM cap applied.
    #   INV-MUB-12: orthogonal to gpu_pool_size_bytes config. As long as a
    #               cpu_index is available this returns a meaningful value.
    #   INV-MUB-14: BFD simulation via _simulate_bfd_chunk_count, not the
    #               naive ceil(sum/chunk) lower bound.
    #
    # Returns empty dict when the engine has no cpu_index or no GPU devices
    # registered; callers must treat {} as "MUB unavailable, skip clamp"
    # (INV-MUB-4 treats "0 bytes" the same way downstream).
    #
    # CST-1: homogeneous GPUs. temp_mem is computed once on devices[0].
    def compute_expand_upper_bound_per_device(self) -> Dict[int, int]:
        # T-1b: prefer the cache populated by _maybe_build_gpu_index. This
        # guarantees the publish value is byte-identical to what startup
        # auto-reserve computed (INV-MUB-9), since a fresh call here would
        # re-run the BFD simulation (deterministic, but two computations
        # invite drift if either side mutates inputs).
        cached = getattr(self, "_cached_mub_per_device", None)
        if cached:
            return dict(cached)

        cpu_index = getattr(self, "_cpu_index", None) or getattr(self, "index", None)
        if cpu_index is None:
            return {}
        devices = getattr(self, "_gpu_device_ids", None) or []
        if not devices:
            return {}

        chunk_size = self._get_pool_chunk_size()
        if chunk_size <= 0:
            return {}
        temp_mem = FaissEngine._estimate_temp_mem_bytes(int(devices[0]))

        list_ids_per_shard = (
            self._list_ids_per_shard if self._list_ids_per_shard else None
        )

        # NOTE: pinned_bytes_per_device is kept for API compatibility but no longer
        # added to the footprint (budget unification: elastic-only MUB).
        # The pinned overhead is tracked in SHM fixed_size instead.
        pinned_cache = getattr(self, "_pinned_oversized_per_device", None) or {}
        pinned_bytes_per_device = [
            int(pinned_cache.get(int(devices[i]), {}).get("pinned_bytes", 0))
            for i in range(len(devices))
        ]

        per_gpu = FaissEngine._compute_per_device_ivf_footprint_bytes(
            cpu_index,
            chunk_size=chunk_size,
            temp_mem=temp_mem,
            list_ids_per_shard=list_ids_per_shard,
            num_gpus=len(devices),
            pinned_bytes_per_device=pinned_bytes_per_device,
        )

        return {int(devices[i]): int(per_gpu[i]) for i in range(len(devices))}

    # NOTE: PIN T-8 — refresh the per-device MUB cache to include
    # pinned_oversized bytes after pinning happens. Invoked in reinit() after
    # _initialize_gpu_ivf_lists (which triggers _chunk_aware_load → pin via T-5)
    # and before _publish_expand_upper_bound (T-2), so the re-publish push the
    # up-to-date value (including pinned) to C++ upperBound_ and MemInfo SHM
    # offset 64. This completes the "reserve → create → pin → recompute MUB →
    # publish" lifecycle for pin_oversized_ivf_lists (INV-PIN-1, -9).
    #
    # No-op when:
    #   - No cpu_index / no GPU devices registered
    #   - _pinned_oversized_per_device is empty (no pinning occurred, either
    #     because no oversized lists exist or pin_oversized_ivf_lists=False)
    #   - chunk_size invalid (pool not yet initialized)
    # In the no-op case, the cache retains its pre-pin value (pool + reserved
    # only), which is exactly correct for INV-PIN-8 (zero regression).
    def _refresh_mub_cache_with_pinned(self) -> None:
        cpu_index = getattr(self, "_cpu_index", None) or getattr(self, "index", None)
        if cpu_index is None:
            return
        devices = getattr(self, "_gpu_device_ids", None) or []
        if not devices:
            return

        pinned_cache = getattr(self, "_pinned_oversized_per_device", None) or {}
        pinned_bytes_per_device = [
            int(pinned_cache.get(int(devices[i]), {}).get("pinned_bytes", 0))
            for i in range(len(devices))
        ]
        if not any(pinned_bytes_per_device):
            # Nothing pinned → cache from _maybe_build_gpu_index is already
            # correct (INV-PIN-8 zero-regression path).
            return

        chunk_size = self._get_pool_chunk_size()
        if chunk_size <= 0:
            return
        temp_mem = FaissEngine._estimate_temp_mem_bytes(int(devices[0]))
        list_ids_per_shard = (
            self._list_ids_per_shard if self._list_ids_per_shard else None
        )

        per_gpu = FaissEngine._compute_per_device_ivf_footprint_bytes(
            cpu_index,
            chunk_size=chunk_size,
            temp_mem=temp_mem,
            list_ids_per_shard=list_ids_per_shard,
            num_gpus=len(devices),
            pinned_bytes_per_device=pinned_bytes_per_device,
        )

        old = dict(self._cached_mub_per_device)
        self._cached_mub_per_device = {
            int(devices[i]): int(per_gpu[i]) for i in range(len(devices))
        }
        logger.info(
            "[MUB] refreshed with pinned bytes: %s (was %s)",
            {k: f"{v / (1024**3):.3f} GiB" for k, v in self._cached_mub_per_device.items()},
            {k: f"{v / (1024**3):.3f} GiB" for k, v in old.items()},
        )

    # NOTE: MUB T-2. Publish the cached per-device upper bound to
    # the two external channels that downstream components consume:
    #
    #   Channel A (C++ pool clamp):
    #     StandardGpuResources::setExpandUpperBound(device, bytes)
    #     — provided by T-3. pollLoop reads upperBound_ and clamps any expand
    #     target that exceeds it, writing ResizeStatus::Partial back to
    #     ShmControlBlock so InfUMA sees the clamp as a first-class outcome.
    #
    #   Channel B (MemInfo SHM observability):
    #     domain_max_size at offset 64 of the 80-byte MemInfo block.
    #     The GMM's FaissConnector reads this value to do client-side pre-
    #     write clamping (T-7) so the happy path avoids issuing Partial
    #     responses at all.
    #
    # Invocation points (INV-MUB-5 — mutation-only, never hot-path):
    #   - FaissEngine.__init__: after _maybe_build_gpu_index returns
    #   - FaissEngine.reinit:   after _register_pool_eviction_callbacks
    # Both sites are one-shot; there is no periodic publish loop.
    #
    # Defensive posture (T-3/T-4 may not be built yet):
    #   - No setExpandUpperBound on the C++ binding → skip channel A silently
    #     (DEBUG log).
    #   - SHM segment missing or smaller than 80 bytes → skip channel B.
    #   - Per-device errors are logged at WARNING and do not abort the
    #     publish loop — an error on GPU i must not prevent GPU i+1 from
    #     being updated.
    #
    # INV-MUB-4: publishing 0 bytes is valid ("not yet computed" signal).
    # Used when _cached_mub_per_device has no entry for a device.
    def _initial_pool_domain_ceiling(self, device_id: int, useful_upper: int) -> int:
        """Include an explicitly admitted startup allocation in the byte domain.

        Full-residency deployments may reserve packing slack above the BFD
        useful footprint. That already allocated state must be a legal source
        and a restorable target for the CMM. This opt-in does not change BFD's
        useful-footprint estimate or authorize growth beyond the original
        explicit pool reservation. The enclosing GMM still conserves its pool.
        """
        if os.getenv("FAISS_BUDGET_DOMAIN_INCLUDE_INITIAL_POOL", "0").lower() not in {
            "1", "true", "yes", "on"
        }:
            return int(useful_upper)
        initial = getattr(self, "_initial_explicit_pool_budgets", {}).get(int(device_id), 0)
        return max(int(useful_upper), int(initial))

    def _publish_expand_upper_bound(self) -> None:
        cache = getattr(self, "_cached_mub_per_device", None) or {}
        resources = getattr(self, "_gpu_resources", None) or []
        devices = getattr(self, "_gpu_device_ids", None) or []

        if not devices:
            logger.debug("[MUB publish] no GPU devices registered; nothing to publish")
            return

        for i, dev in enumerate(devices):
            dev_id = int(dev)
            useful_upper = int(cache.get(dev_id, 0))
            mub = self._initial_pool_domain_ceiling(dev_id, useful_upper)
            if mub != useful_upper:
                logger.info(
                    "[BudgetDomain] GPU %d: full-start endpoint=%d, useful footprint=%d",
                    dev_id, mub, useful_upper,
                )

            # Channel A: C++ pool clamp (T-3)
            res = resources[i] if i < len(resources) else None
            if res is not None and hasattr(res, "setExpandUpperBound"):
                try:
                    res.setExpandUpperBound(dev_id, mub)
                    logger.debug(
                        "[MUB publish] GPU %d: C++ setExpandUpperBound(%d) OK "
                        "(%.2f GiB)", dev_id, mub, mub / (1024 ** 3),
                    )
                except Exception as exc:
                    logger.warning(
                        "[MUB publish] GPU %d: C++ setExpandUpperBound failed: %s",
                        dev_id, exc,
                    )
            else:
                logger.debug(
                    "[MUB publish] GPU %d: C++ setExpandUpperBound not available "
                    "(pre-T-3 build); skipping channel A", dev_id,
                )

            # Channel B: portable budget-domain maximum at offset 64.
            try:
                self._write_upper_bound_to_shm(dev_id, mub)
            except Exception as exc:
                logger.warning(
                    "[MUB publish] GPU %d: SHM upper_bound write failed: %s",
                    dev_id, exc,
                )

    # Direct SHM mirror for domain_max_size at offset 64.  The preceding
    # fields are owned by the legacy Faiss memory-accounting protocol and
    # must not be overwritten.  Kept private because the byte layout is a
    # protocol contract
    # owned jointly by C++ (MemInfoBlock in StandardGpuResources.cpp) and
    # infuma/types.py (FAISS_MEM_INFO_FIELDS, added in T-8).
    #
    # Safety: mmap writes past ftruncate size cause SIGBUS, so we pre-check
    # the file size.
    def _write_upper_bound_to_shm(
        self, device_id: int, upper_bound_bytes: int
    ) -> None:
        import os
        import struct

        shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
        if not os.path.exists(shm_path):
            logger.debug(
                "[MUB publish] GPU %d: SHM %s absent (pool may not be "
                "initialized yet); skipping channel B",
                device_id, shm_path,
            )
            return

        size = os.stat(shm_path).st_size
        if size < 80:
            logger.debug(
                "[MUB publish] GPU %d: SHM size %d < 80 bytes; skipping "
                "budget-domain write. Rebuild the in-tree Faiss extension.",
                device_id, size,
            )
            return

        with open(shm_path, "r+b") as f:
            f.seek(64)
            f.write(struct.pack("=q", int(upper_bound_bytes)))
        logger.debug(
            "[MUB publish] GPU %d: SHM offset 64 written with domain_max=%d "
            "(%.2f GiB)",
            device_id, upper_bound_bytes, upper_bound_bytes / (1024 ** 3),
        )

    def _maybe_build_gpu_index(self, config: FaissEnginConfig) -> None:
        """Optionally move the loaded CPU index to GPU(s)."""
        logger.debug(f"_maybe_build_gpu_index: entry, gpu_enabled={getattr(config, 'gpu_enabled', False)}")
        if not bool(getattr(config, "gpu_enabled", False)):
            logger.debug("_maybe_build_gpu_index: early return - gpu_enabled=False")
            return

        if not hasattr(faiss, "get_num_gpus") or faiss.get_num_gpus() <= 0:
            raise EngineError("gpu_enabled=True but no GPUs are available")

        # Avoid rebuilding if the index already appears to be GPU-backed.
        # (We keep this heuristic conservative.)
        if self.index is None:
            raise EngineError("index is not initialized")

        cpu_index = self.index

        devices = getattr(config, "gpu_devices", None)
        ngpu = int(getattr(config, "gpu_ngpu", 0) or 0)
        if devices is None:
            if ngpu <= 0:
                # Backward-compatible default: use GPU 0.
                devices = [0]
            else:
                devices = list(range(ngpu))
        else:
            devices = list(devices)

        if not devices:
            raise EngineError("gpu_devices must not be empty when gpu_enabled=True")

        # Validate device IDs
        for d in devices:
            if int(d) < 0:
                raise EngineError(f"invalid GPU device id: {d!r}")

        # Normalize miss policy early as it affects how we build sharded indices.
        miss_policy = str(getattr(config, "gpu_miss_policy", "error") or "").strip().lower()

        # Compute *local* Embedder memory overhead on shared GPUs so that
        # _compute_auto_pool_size can reserve space.  A remote Embedder is a
        # separate CMM with its own GMM budget, even when it happens to use the
        # same physical GPU.  Charging it here as well would double-count the
        # weight state and silently shrink the IVF component's feasible domain.
        emb_device_str = getattr(self, '_embedding_device', None)
        emb_devices = getattr(self, '_embedding_devices', [])
        shared_device_indices: List[int] = []  # indices into `devices` list
        remote_embedder = (
            os.getenv("FAISS_EMBEDDER_MODE", "").strip().lower() == "remote"
        )
        if not remote_embedder and emb_device_str and emb_device_str.startswith("cuda:"):
            emb_dev_id = int(emb_device_str.split(":")[1])
            for i, d in enumerate(devices):
                if d == emb_dev_id:
                    shared_device_indices.append(i)
            for ed in emb_devices:
                for i, d in enumerate(devices):
                    if d == ed and i not in shared_device_indices:
                        shared_device_indices.append(i)
        if shared_device_indices:
            model_path = getattr(config, 'retrieval_model_path', '')
            use_fp16 = getattr(config, 'retrieval_use_fp16', False)
            embedding_overhead = FaissEngine._estimate_encoder_mem_bytes(
                model_path, use_fp16
            )
            logger.info(
                "Reserving %.2f GiB for Embedder on shared GPU(s): %s",
                embedding_overhead / (1024**3),
                [devices[i] for i in shared_device_indices],
            )
        else:
            embedding_overhead = 0
            if remote_embedder:
                logger.info(
                    "Remote Embedder is independently budgeted; no Embedder "
                    "weight reservation is charged to the IVF component"
                )

        # NOTE: MUB T-1b: Compute per-device Max-Useful-Budget
        # ONCE up front so that auto-reserve (below) and _publish_expand_upper_bound
        # (T-2) use the exact same numbers (INV-MUB-9). Runs regardless of
        # gpu_pool_size_bytes config (INV-MUB-12): even when the user specifies
        # a concrete pool_size, we still publish the logical upper bound so
        # InfUMA can clamp subsequent expand requests.
        # The helper does NOT apply VRAM cap (INV-MUB-11); cap is applied only
        # on the reservation path via _compute_auto_pool_size's _cap_pool.
        # CST-1: homogeneous GPUs — temp_mem uses device[0] as reference.
        _mub_shard_type = int(getattr(config, "gpu_shard_type", 5) or 5)
        _mub_chunk_size = self._get_pool_chunk_size()
        _mub_temp_mem = self._estimate_temp_mem_bytes(int(devices[0]))
        _mub_raw_list = FaissEngine._compute_per_device_ivf_footprint_bytes(
            cpu_index,
            chunk_size=_mub_chunk_size,
            temp_mem=_mub_temp_mem,
            num_gpus=len(devices),
            shard_type=_mub_shard_type,
        )
        self._cached_mub_per_device = {
            int(devices[i]): int(_mub_raw_list[i]) for i in range(len(devices))
        }
        logger.info(
            "[MUB] cached per-device upper bound: %s",
            {k: f"{v / (1024**3):.2f} GiB" for k, v in self._cached_mub_per_device.items()},
        )

        # Single GPU
        if len(devices) == 1:
            logger.debug(f"_maybe_build_gpu_index: single-GPU path, device={devices[0]}")
            dev = int(devices[0])
            res = faiss.StandardGpuResources()
            # NOTE: Set TemporaryMemoryBuffer (Reserved Memory) size
            # BEFORE setDeviceMemoryReservation so the pool ctor sees the correct
            # reservedBytes_. Default: proportional (5% of VRAM, capped 1.5 GiB,
            # floored 128 MiB). Explicit override via gpu_temp_memory_bytes config.
            temp_mem = self._estimate_temp_mem_bytes(dev)
            configured_temp = int(getattr(config, 'gpu_temp_memory_bytes', -1))
            if configured_temp >= 0:
                temp_mem = min(temp_mem, configured_temp)  # Cap at proportional ceiling
            if hasattr(res, 'setTempMemory'):
                res.setTempMemory(temp_mem)
                logger.info(
                    "[POOL] GPU %d: tempMem (Reserved Memory) = %d B (%.2f GiB)",
                    dev, temp_mem, temp_mem / (1024**3),
                )
            # Pool size: -1 = auto (IVF capacity + tempMem), >=0 = explicit bytes
            pool_size = int(getattr(config, 'gpu_pool_size_bytes', -1))
            if pool_size == -1:
                pool_size = self._compute_auto_pool_size(
                    cpu_index, dev,
                    embedding_overhead_bytes=embedding_overhead,
                    embedding_shared_indices=shared_device_indices,
                    chunk_size_bytes=self._get_pool_chunk_size(),
                )
            temp_mem = self._estimate_temp_mem_bytes(dev)
            if pool_size == 0 and miss_policy not in (
                "cpu_offload", "cpuoffload"
            ):
                logger.warning(
                    "GPU elastic_pool_size = 0 bytes. No IVF data can be "
                    "loaded to GPU. Search service unavailable until "
                    "memory budget is expanded via InfUMA.",
                )
            self._initial_explicit_pool_budgets = (
                {dev: pool_size} if int(getattr(config, 'gpu_pool_size_bytes', -1)) >= 0 else {}
            )
            # INV-MUB-9: reservation == published elastic_MUB unless
            # VRAM cap engaged. Warn so the shortfall is visible in deployment.
            _mub_for_dev = self._cached_mub_per_device.get(dev, 0)
            if 0 <= pool_size < _mub_for_dev:
                logger.warning(
                    "[MUB] GPU %d: initial reservation %d B (%.2f GiB) < MUB "
                    "%d B (%.2f GiB); VRAM cap likely engaged. InfUMA may "
                    "still request expand up to MUB via budget channel.",
                    dev, pool_size, pool_size / (1024**3),
                    _mub_for_dev, _mub_for_dev / (1024**3),
                )
            if pool_size >= 0 and hasattr(res, 'setDeviceMemoryReservation'):
                # NOTE: INV-HET-SC-1 — apply min-chunk override
                # BEFORE setDeviceMemoryReservation so it's captured at pool
                # ctor time. 0 = use C++ default (kDefaultMinChunkSize).
                _chunk_override = int(
                    getattr(config, 'gpu_pool_chunk_size_bytes', 0) or 0
                )
                if _chunk_override > 0 and hasattr(res, 'setPoolMinChunkSize'):
                    res.setPoolMinChunkSize(_chunk_override)
                    logger.info(
                        "[POOL] GPU %d: min_chunk_size override = %d B "
                        "(%.2f GiB) — single-chunk mode",
                        dev, _chunk_override,
                        _chunk_override / (1024 ** 3),
                    )
                res.setDeviceMemoryReservation(pool_size)

            # NOTE: Unified decoupled initialization:
            # Use copyFromSelective for all modes to ensure Pool and data are decoupled.
            # Pool starts empty; data is filled by Placement strategy.
            try:
                cfg = faiss.GpuIndexIVFFlatConfig()
                cfg.device = dev
                gpu_index = faiss.GpuIndexIVFFlat(
                    res, cpu_index.d, cpu_index.nlist,
                    cpu_index.metric_type, cfg
                )
                # Set miss policy based on config
                if miss_policy in {"cpu_offload", "cpuoffload"}:
                    if hasattr(faiss, 'IvfListMissPolicy_CpuOffload'):
                        gpu_index.setMissPolicy(faiss.IvfListMissPolicy_CpuOffload)
                elif miss_policy in {"auto_fetch", "autofetch"}:
                    if hasattr(faiss, 'IvfListMissPolicy_AutoFetch'):
                        gpu_index.setMissPolicy(faiss.IvfListMissPolicy_AutoFetch)
                # Empty preload: Pool starts empty, data filled by Placement strategy
                faiss.init_ivf_lists_from_cpu(gpu_index, cpu_index, [])
                self.index = gpu_index
                self._apply_cpu_offload_profiling(config, gpu_index)
            except Exception as exc:
                raise EngineError(f"failed to build GPU index on device {dev}") from exc
            self._gpu_resources = [res]
            self._gpu_device_ids = [dev]
            self._gpu_resource_ref = res  # Keep a direct reference to prevent GC
            logger.debug(f"_maybe_build_gpu_index: single-GPU complete, index type = {type(self.index).__name__}")
            return

        # Multi GPU
        logger.debug(f"_maybe_build_gpu_index: multi-GPU path, devices={devices}")
        if not bool(getattr(config, "gpu_shard", True)):
            raise EngineError(
                "multi-GPU replicas are not implemented in Engine; "
                "set gpu_shard=True"
            )

        shard_type = int(getattr(config, "gpu_shard_type", 5) or 5)
        common_ivf_quantizer = bool(getattr(config, "gpu_common_ivf_quantizer", True))
        use_cuvs = bool(getattr(config, "gpu_use_cuvs", False))

        res_list = [faiss.StandardGpuResources() for _ in devices]
        # NOTE: Set TemporaryMemoryBuffer (Reserved Memory) for
        # every GPU resource BEFORE setDeviceMemoryReservation. Proportional
        # default or explicit override via gpu_temp_memory_bytes config.
        ref_dev = int(devices[0])
        temp_mem = self._estimate_temp_mem_bytes(ref_dev)
        configured_temp = int(getattr(config, 'gpu_temp_memory_bytes', -1))
        if configured_temp >= 0:
            temp_mem = min(temp_mem, configured_temp)  # Cap at proportional ceiling
        for i, res in enumerate(res_list):
            dev_i = int(devices[i])
            if hasattr(res, 'setTempMemory'):
                res.setTempMemory(temp_mem)
        logger.info(
            "[POOL] multi-GPU: tempMem (Reserved Memory) = %d B (%.2f GiB) per device",
            temp_mem, temp_mem / (1024**3),
        )
        # Pool size: -1 = auto (elastic pool only, does NOT include temp_mem), >=0 = explicit bytes.
        # Budget unification: pool_size is now the elastic budget (pool-only).
        # Fixed overhead is tracked separately in SHM fixed_size.
        # NOTE: MUB T-1b: pre-existing bug (MUB-P0-5) fixed here.
        # Previously _compute_auto_pool_size was called with return_per_gpu=False
        # (default) which returned max(per_gpu_pool), and every GPU got the
        # same max reservation ("uniform allocation"). This wasted VRAM on
        # GPUs owning smaller shards. We now use return_per_gpu=True and
        # reserve per-device, matching the per-device published MUB so
        # INV-MUB-6 (per-device independence) and INV-MUB-9 (reservation ==
        # MUB barring VRAM cap) both hold.
        configured_pool_size = int(getattr(config, 'gpu_pool_size_bytes', -1))
        logger.debug(f"_maybe_build_gpu_index: initial pool_size from config = {configured_pool_size}")
        logger.debug(f"_maybe_build_gpu_index: cpu_index.ntotal = {cpu_index.ntotal}, cpu_index.d = {cpu_index.d}")
        if configured_pool_size == -1:
            pool_sizes_per_dev = self._compute_auto_pool_size(
                cpu_index, ref_dev, num_gpus=len(devices), shard_type=shard_type,
                embedding_overhead_bytes=embedding_overhead,
                embedding_shared_indices=shared_device_indices,
                chunk_size_bytes=self._get_pool_chunk_size(),
                return_per_gpu=True,
            )
        else:
            # User-specified pool size applies uniformly to every device
            # (matches legacy behavior for the explicit-value path).
            pool_sizes_per_dev = [configured_pool_size] * len(devices)
        self._initial_explicit_pool_budgets = (
            {int(dev): int(size) for dev, size in zip(devices, pool_sizes_per_dev)}
            if configured_pool_size >= 0 else {}
        )
        logger.debug(f"_maybe_build_gpu_index: per-device pool_sizes = {pool_sizes_per_dev}")
        logger.debug(f"_maybe_build_gpu_index: temp_mem = {temp_mem} bytes ({temp_mem / (1024**3):.2f} GB)")
        for i, res in enumerate(res_list):
            dev_i = int(devices[i])
            pool_size_i = int(pool_sizes_per_dev[i])
            if pool_size_i == 0 and miss_policy not in (
                "cpu_offload", "cpuoffload"
            ):
                logger.warning(
                    "GPU %d elastic_pool_size = 0 bytes. No IVF data can be "
                    "loaded to GPU. Search service unavailable until memory "
                    "budget is expanded via InfUMA.",
                    dev_i,
                )
            # INV-MUB-9: log when reservation falls short of published elastic MUB.
            _mub_for_dev = self._cached_mub_per_device.get(dev_i, 0)
            if 0 <= pool_size_i < _mub_for_dev:
                logger.warning(
                    "[MUB] GPU %d: initial reservation %d B (%.2f GiB) < MUB "
                    "%d B (%.2f GiB); VRAM cap likely engaged.",
                    dev_i, pool_size_i, pool_size_i / (1024**3),
                    _mub_for_dev, _mub_for_dev / (1024**3),
                )
            if pool_size_i >= 0 and hasattr(res, 'setDeviceMemoryReservation'):
                logger.debug(f"_maybe_build_gpu_index: setting pool reservation for GPU {dev_i} = {pool_size_i} bytes")
                # NOTE: INV-HET-SC-1 — apply min-chunk override
                # BEFORE setDeviceMemoryReservation so it's captured at pool
                # ctor time. 0 = use C++ default (kDefaultMinChunkSize).
                _chunk_override = int(
                    getattr(config, 'gpu_pool_chunk_size_bytes', 0) or 0
                )
                if _chunk_override > 0 and hasattr(res, 'setPoolMinChunkSize'):
                    res.setPoolMinChunkSize(_chunk_override)
                    logger.info(
                        "[POOL] GPU %d: min_chunk_size override = %d B "
                        "(%.2f GiB) — single-chunk mode",
                        dev_i, _chunk_override,
                        _chunk_override / (1024 ** 3),
                    )
                res.setDeviceMemoryReservation(pool_size_i)
                # Verify the reservation was successful by checking pool stats
                if hasattr(res, 'getPreallocPoolStatsForDevice'):
                    try:
                        stats = res.getPreallocPoolStatsForDevice(dev_i)
                        logger.debug(f"_maybe_build_gpu_index: GPU {dev_i} pool stats after reservation:")
                        logger.debug(f"  totalBytes = {stats.totalBytes} ({stats.totalBytes / (1024**3):.2f} GB)")
                        logger.debug(f"  freeBytes = {stats.freeBytes} ({stats.freeBytes / (1024**3):.2f} GB)")
                        logger.debug(f"  reservedBytes = {stats.reservedBytes} ({stats.reservedBytes / (1024**3):.2f} GB)")
                    except Exception as e:
                        logger.debug(f"_maybe_build_gpu_index: failed to get pool stats for GPU {dev_i}: {e}")
        self._gpu_resources = res_list
        self._gpu_device_ids = list(devices)

        # NOTE: Use decoupled initialization for cpu_offload AND auto_fetch modes.
        # This creates shards with empty IVF lists, then loads data via Placement strategy.
        # The standard cloner (index_cpu_to_gpu_multiple_py) tries to allocate ALL IVF data
        # during index creation, which fails if pool is not large enough.
        if miss_policy in {"cpu_offload", "cpuoffload", "auto_fetch", "autofetch"}:
            if not hasattr(faiss, "build_sharded_ivfflat_cpu_offload_index"):
                raise EngineError(
                    f"gpu_miss_policy='{miss_policy}' requires "
                    "build_sharded_ivfflat_cpu_offload_index helper"
                )
            logger.debug(f"_maybe_build_gpu_index: using decoupled initialization for miss_policy={miss_policy}")
            try:
                # Empty preload lists - pool starts empty, data loaded by Placement strategy
                index_shards, cpu_backings, list_ids_per_shard, list_to_shard = (
                    faiss.build_sharded_ivfflat_cpu_offload_index(
                        cpu_index,
                        gpus=devices,
                        resources=res_list,
                        shard_type=shard_type,
                        preload_list_ids_per_shard=None,  # Empty preload
                        use_cuvs=use_cuvs,
                        shard_threaded=bool(getattr(
                            config, "cpu_offload_shard_threaded", True
                        )),
                    )
                )
            except Exception as exc:
                logger.debug(f"_maybe_build_gpu_index: build_sharded_ivfflat_cpu_offload_index FAILED: {exc}")
                raise EngineError("failed to build sharded GPU index") from exc

            logger.debug(f"_maybe_build_gpu_index: IndexShardsIVF created, type = {type(index_shards).__name__}")

            # Store partition info for per-shard placement strategy
            self._list_ids_per_shard = [list(ids) for ids in list_ids_per_shard]
            self._list_to_shard = list(list_to_shard)
            logger.debug(f"_maybe_build_gpu_index: stored partition info, {len(self._list_ids_per_shard)} shards")

            # Set miss policy on each shard
            if miss_policy in {"auto_fetch", "autofetch"}:
                logger.debug("_maybe_build_gpu_index: setting AutoFetch miss policy on shards")
                n_shards = int(index_shards.count()) if hasattr(index_shards, 'count') else 0
                for i in range(n_shards):
                    try:
                        shard = faiss.downcast_index(index_shards.at(i))
                        if hasattr(shard, 'setMissPolicy') and hasattr(faiss, 'IvfListMissPolicy_AutoFetch'):
                            shard.setMissPolicy(faiss.IvfListMissPolicy_AutoFetch)
                            logger.debug(f"_maybe_build_gpu_index: set AutoFetch on shard {i}")
                    except Exception as e:
                        logger.debug(f"_maybe_build_gpu_index: failed to set miss policy on shard {i}: {e}")
            else:
                # cpu_offload mode: miss policy is already set by build_sharded_ivfflat_cpu_offload_index
                logger.debug("_maybe_build_gpu_index: cpu_offload mode - miss policy set by builder")

            # Keep explicit references as well (in addition to referenced_objects)
            # to avoid accidental GC in long-lived servers.
            self._cpu_shard_backings = cpu_backings
            self.index = index_shards
            logger.debug("_maybe_build_gpu_index: decoupled initialization complete")

            # (A) Apply per-shard OMP thread cap — see
            # docs/cpu_offload_highrps_AUDIT.md INV-OMP-*.
            self._apply_omp_threads_per_shard(config, nshard=len(devices))

            # (C) INV-CO-7: plumb fast-path toggle from config to each shard.
            self._apply_cpu_offload_fastpath_flag(config, index_shards)

            # Optional per-request CpuOffload timing / JSONL logging.
            self._apply_cpu_offload_profiling(config, index_shards)

            # (Session-Aware V2) plumb activation_decay_interval per shard.
            self._apply_activation_decay_interval(config, index_shards)
            return

        # Error mode: use the standard multi-GPU cloner
        # Note: This may fail if pool is not large enough to hold all IVF data
        logger.debug("_maybe_build_gpu_index: using standard cloner for miss_policy=error")
        co = faiss.GpuMultipleClonerOptions()
        co.shard = True
        co.shard_type = shard_type
        co.common_ivf_quantizer = common_ivf_quantizer
        co.use_cuvs = use_cuvs
        try:
            self.index = faiss.index_cpu_to_gpu_multiple_py(res_list, cpu_index, co, devices)
            logger.debug(f"_maybe_build_gpu_index: multi-GPU index created, type = {type(self.index).__name__}")
            logger.debug(f"_maybe_build_gpu_index: index.count() available = {hasattr(self.index, 'count')}")
            logger.debug(f"_maybe_build_gpu_index: index.at() available = {hasattr(self.index, 'at')}")
        except Exception as exc:
            logger.debug(f"_maybe_build_gpu_index: FAILED with exception: {type(exc).__name__}: {exc}")
            raise EngineError("failed to build sharded GPU index") from exc

        # Fix up the dangling externalIndex_ on each shard.
        # After cloning, each shard's externalIndex_ points to a destroyed
        # temporary CPU index (stack variable in GpuCloner.cpp). Replace it
        # with the stable original cpu_index for no-copy eviction support.
        use_no_copy = bool(getattr(config, "gpu_no_copy_evict", True))
        if use_no_copy and hasattr(faiss, "set_external_backing_for_shards"):
            try:
                faiss.set_external_backing_for_shards(self.index, cpu_index)
                # NOTE: T-N (audit P2-3 fix): keep at most ONE
                # backing reference per index. Previous code appended on
                # every _maybe_build_gpu_index call, leaking the original
                # cpu_index on each rebuild. Replace the list outright so
                # the GC can reclaim the stale reference.
                self.index.referenced_objects = [cpu_index]
            except Exception as exc:
                logger.warning(
                    "Failed to set external backing for noCopyEvict: %s. "
                    "Eviction will use GPU->CPU copy.",
                    exc,
                )
        logger.debug(f"_maybe_build_gpu_index: _gpu_resources = {len(self._gpu_resources) if self._gpu_resources else None}")
        logger.debug(f"_maybe_build_gpu_index: _gpu_device_ids = {self._gpu_device_ids}")

        # NOTE: Register C++ pool eviction callback so shrink can
        # trigger Python-driven IVF list eviction when chunkAwareEvict_ runs.
        self._register_pool_eviction_callbacks()

    def _apply_omp_threads_per_shard(
        self, config: FaissEnginConfig, *, nshard: int
    ) -> None:
        """Apply per-shard OpenMP thread cap for cpu_offload / auto_fetch.

        See docs/cpu_offload_highrps_AUDIT.md INV-OMP-1..4. This only fires
        when the engine sits on a multi-shard IndexShardsIVF and uses a
        miss policy that drives concurrent CPU IVF searches inside each
        shard's externalIndex_.
        """
        # INV-OMP-1: pure CPU mode never touches the global OMP setting.
        if not bool(getattr(config, "gpu_enabled", False)):
            return

        miss_policy = str(
            getattr(config, "gpu_miss_policy", "error") or "error"
        ).strip().lower()
        if miss_policy not in {"cpu_offload", "cpuoffload", "auto_fetch", "autofetch"}:
            return

        # Single-shard cpu_offload has no oversubscription issue.
        if nshard < 2:
            return

        # INV-OMP-4: explicit non-positive value disables the cap entirely.
        configured = getattr(config, "cpu_offload_omp_threads_per_shard", None)
        if configured is not None and int(configured) <= 0:
            logger.info(
                "[OMP] per-shard threads cap disabled by config "
                "(value=%d)", int(configured),
            )
            return

        # INV-OMP-2: auto = max(1, cpu_count // nshard); explicit >0 wins.
        if configured is None:
            cpu_count = os.cpu_count() or 1
            threads = max(1, cpu_count // max(1, nshard))
            origin = "auto"
        else:
            cpu_count = os.cpu_count() or 0
            threads = int(configured)
            origin = "config"

        try:
            if hasattr(faiss, "omp_set_num_threads"):
                faiss.omp_set_num_threads(int(threads))
            else:
                logger.warning(
                    "[OMP] faiss.omp_set_num_threads unavailable — skipping cap"
                )
                return
        except Exception as exc:
            logger.warning("[OMP] failed to set per-shard threads: %s", exc)
            return

        # INV-OMP-3: log the effective setting for debuggability.
        try:
            actual = (
                int(faiss.omp_get_max_threads())
                if hasattr(faiss, "omp_get_max_threads")
                else threads
            )
        except Exception:
            actual = threads
        logger.info(
            "[OMP] per-shard threads = %d (origin=%s, cpu_count=%d, "
            "nshard=%d, miss_policy=%s, faiss.omp_get_max_threads=%d)",
            int(threads), origin, int(cpu_count), int(nshard),
            miss_policy, int(actual),
        )

    def _cpu_offload_ivfflat_targets(self, index) -> List[Any]:
        """Return GpuIndexIVFFlat targets for CpuOffload runtime flags."""
        try:
            n_shards = int(index.count()) if hasattr(index, "count") else 0
        except Exception:
            n_shards = 0
        targets: List[Any] = []
        if n_shards > 0 and hasattr(index, "at"):
            for i in range(n_shards):
                try:
                    shard = faiss.downcast_index(index.at(i))
                except Exception:
                    continue
                if shard is not None:
                    targets.append(shard)
            return targets
        return [index]

    def _apply_cpu_offload_fastpath_flag(
        self, config: FaissEnginConfig, index
    ) -> None:
        """Plumb cpu_offload_fastpath_enabled to GpuIndexIVFFlat target(s)."""
        enabled = bool(getattr(config, "cpu_offload_fastpath_enabled", True))
        targets = self._cpu_offload_ivfflat_targets(index)
        applied = 0
        for i, target in enumerate(targets):
            if hasattr(target, "setCpuOffloadFastPathEnabled"):
                try:
                    target.setCpuOffloadFastPathEnabled(enabled)
                    applied += 1
                except Exception as exc:
                    logger.debug(
                        "_apply_cpu_offload_fastpath_flag: target %d "
                        "setCpuOffloadFastPathEnabled(%s) failed: %s",
                        i, enabled, exc,
                    )
        total = len(targets)
        if total > 0 and applied == total:
            logger.info(
                "[CO-FastPath] enabled=%s applied to %d target(s)",
                enabled, applied,
            )
        elif applied > 0:
            logger.warning(
                "[CO-FastPath] enabled=%s applied to %d/%d target(s) "
                "(some targets lacked setCpuOffloadFastPathEnabled)",
                enabled, applied, total,
            )
        else:
            logger.debug(
                "[CO-FastPath] no targets exposed "
                "setCpuOffloadFastPathEnabled (skipped)"
            )

    def _apply_cpu_offload_experiment_flags(
        self, config: FaissEnginConfig, index
    ) -> None:
        """Apply CpuOffload experiment knobs that live on GpuIndexIVFFlat."""
        targets = self._cpu_offload_ivfflat_targets(index)

        parallel_mode = getattr(config, "cpu_offload_external_parallel_mode", None)
        if parallel_mode is not None:
            applied = 0
            mode = int(parallel_mode)
            for i, target in enumerate(targets):
                if hasattr(target, "setCpuOffloadExternalParallelMode"):
                    try:
                        target.setCpuOffloadExternalParallelMode(mode)
                        applied += 1
                    except Exception as exc:
                        logger.warning(
                            "[CO-ExternalParallel] target %d mode=%d failed: %s",
                            i, mode, exc,
                        )
            logger.info(
                "[CO-ExternalParallel] mode=%d applied to %d/%d target(s)",
                mode, applied, len(targets),
            )

        min_fraction = float(
            getattr(config, "cpu_offload_min_gpu_probe_fraction", 0.0) or 0.0
        )
        if min_fraction > 0.0:
            applied = 0
            for i, target in enumerate(targets):
                if hasattr(target, "setCpuOffloadMinGpuProbeFraction"):
                    try:
                        target.setCpuOffloadMinGpuProbeFraction(min_fraction)
                        applied += 1
                    except Exception as exc:
                        logger.warning(
                            "[CO-ProbeFallback] target %d fraction=%.6f failed: %s",
                            i, min_fraction, exc,
                        )
            logger.info(
                "[CO-ProbeFallback] min_gpu_probe_fraction=%.6f applied to "
                "%d/%d target(s)",
                min_fraction, applied, len(targets),
            )

        bool_knobs = [
            (
                "cpu_offload_compact_mixed_enabled",
                "setCpuOffloadCompactMixedEnabled",
                "[CO-CompactMixed]",
                True,
            ),
            (
                "cpu_offload_overlap_mixed_enabled",
                "setCpuOffloadOverlapMixedEnabled",
                "[CO-OverlapMixed]",
                True,
            ),
            (
                "cpu_offload_scratch_enabled",
                "setCpuOffloadScratchEnabled",
                "[CO-Scratch]",
                True,
            ),
        ]
        for config_name, setter_name, log_name, default_value in bool_knobs:
            enabled = bool(getattr(config, config_name, default_value))
            applied = 0
            for i, target in enumerate(targets):
                setter = getattr(target, setter_name, None)
                if setter is None:
                    continue
                try:
                    setter(enabled)
                    applied += 1
                except Exception as exc:
                    logger.warning(
                        "%s target %d enabled=%s failed: %s",
                        log_name,
                        i,
                        enabled,
                        exc,
                    )
            logger.info(
                "%s enabled=%s applied to %d/%d target(s)",
                log_name,
                enabled,
                applied,
                len(targets),
            )

    def _apply_cpu_offload_profiling(
        self, config: FaissEnginConfig, index
    ) -> None:
        """Enable detailed CpuOffload timing on GPU IVF shards if requested."""
        enabled = bool(getattr(config, "cpu_offload_profiling_enabled", False))
        if not enabled:
            return

        log_path = getattr(config, "cpu_offload_profile_log_path", None)
        if log_path:
            try:
                Path(str(log_path)).parent.mkdir(parents=True, exist_ok=True)
            except Exception as exc:
                logger.warning(
                    "[CO-Profile] failed to create log directory for %s: %s",
                    log_path, exc,
                )

        helper = getattr(faiss, "set_cpu_offload_profiling", None)
        if callable(helper):
            try:
                helper(index, True, log_path=log_path)
                logger.info(
                    "[CO-Profile] enabled for CpuOffload index(es); log=%s",
                    log_path or os.environ.get("FAISS_CPU_OFFLOAD_PROFILE_LOG"),
                )
                return
            except Exception as exc:
                logger.warning(
                    "[CO-Profile] helper failed, falling back to direct shard "
                    "iteration: %s",
                    exc,
                )

        targets = []
        if hasattr(index, "setCpuOffloadProfilingEnabled"):
            targets.append(index)
        else:
            try:
                n_shards = int(index.count()) if hasattr(index, "count") else 0
            except Exception:
                n_shards = 0
            for i in range(n_shards):
                try:
                    shard = faiss.downcast_index(index.at(i))
                except Exception:
                    continue
                if hasattr(shard, "setCpuOffloadProfilingEnabled"):
                    targets.append(shard)

        if log_path:
            os.environ["FAISS_CPU_OFFLOAD_PROFILE_LOG"] = str(log_path)
        for target in targets:
            try:
                target.setCpuOffloadProfilingEnabled(True)
            except Exception as exc:
                logger.debug(
                    "[CO-Profile] setCpuOffloadProfilingEnabled failed: %s",
                    exc,
                )
        if targets:
            logger.info(
                "[CO-Profile] enabled for %d index(es); log=%s",
                len(targets),
                log_path or os.environ.get("FAISS_CPU_OFFLOAD_PROFILE_LOG"),
            )
        else:
            logger.warning(
                "[CO-Profile] requested but no GpuIndexIVFFlat target exposed "
                "setCpuOffloadProfilingEnabled"
            )

    def _apply_activation_decay_interval(
        self, config: FaissEnginConfig, index_shards
    ) -> None:
        """Plumb FaissEnginConfig.activation_decay_interval to each shard.

        See docs/data_swap_simulation_REPORT_V2.md §6 — V2 trace simulation
        shows lfu_decay64 (decay_interval=64) is the strongest hit-rate
        strategy across all GPU budgets in the agent-search workload.

        Default 64 ⇒ every 64 logical search batches, the per-list
        ``probe_count`` is halved. Staged adapters issue multiple backend
        ``search_preassigned`` calls per logical batch, so their native
        interval is multiplied by the derived stage count. This preserves the
        same logical half-life without adding another configuration knob.

        Set to 0 to disable (legacy behavior).
        """
        interval = int(getattr(config, "activation_decay_interval", 0) or 0)
        if interval <= 0:
            return
        backend_interval, stage_count, strategy = (
            self._resolve_activation_decay_backend_interval(config, interval)
        )
        try:
            n_shards = (
                int(index_shards.count())
                if hasattr(index_shards, "count")
                else 0
            )
        except Exception:
            n_shards = 0
        applied = 0
        for i in range(n_shards):
            try:
                shard = faiss.downcast_index(index_shards.at(i))
            except Exception:
                continue
            if hasattr(shard, "setActivationDecayInterval"):
                try:
                    shard.setActivationDecayInterval(backend_interval)
                    applied += 1
                except Exception as exc:
                    logger.debug(
                        "_apply_activation_decay_interval: shard %d "
                        "setActivationDecayInterval(%d) failed: %s",
                        i, backend_interval, exc,
                    )
        if applied == n_shards and n_shards > 0:
            logger.info(
                "[ActivationDecay] logical_interval=%d backend_interval=%d "
                "stages=%d strategy=%s applied to %d shard(s)",
                interval, backend_interval, stage_count, strategy, applied,
            )
        elif applied > 0:
            logger.warning(
                "[ActivationDecay] logical_interval=%d backend_interval=%d "
                "stages=%d strategy=%s applied to %d/%d shard(s)",
                interval, backend_interval, stage_count, strategy,
                applied, n_shards,
            )
        else:
            logger.debug(
                "[ActivationDecay] no shards exposed "
                "setActivationDecayInterval (skipped)"
            )

    @staticmethod
    def _resolve_activation_decay_backend_interval(
        config: FaissEnginConfig, logical_interval: int
    ) -> Tuple[int, int, str]:
        """Map a logical decay interval to native staged-search calls."""
        from .scheduling import resolve_strategy_from_legacy

        interval = int(logical_interval)
        if interval <= 0:
            return interval, 1, resolve_strategy_from_legacy(config)

        strategy = resolve_strategy_from_legacy(config)
        stage_field = {
            "ours": "ours_nprobe_minibatch",
            "heterag": "heterag_nprobe_minibatch",
        }.get(strategy)
        total_nprobe = int(getattr(config, "nprobe", 0) or 0)
        if stage_field is None or total_nprobe <= 0:
            return interval, 1, strategy

        stage_size = int(getattr(config, stage_field, 0) or 0)
        if stage_size <= 0:
            stage_size = total_nprobe
        stage_size = min(stage_size, total_nprobe)
        stage_count = max(1, (total_nprobe + stage_size - 1) // stage_size)
        return interval * stage_count, stage_count, strategy

    def _register_pool_eviction_callbacks(self) -> None:
        """Register PyCallbackPoolEviction with each GPU resource's pool.

        This bridges C++ PreallocMemoryPool::chunkAwareEvict_() to Python
        _evict_one_list() so shrink can free chunks that hold IVF data.
        """
        if not getattr(self, "_gpu_eviction_supported", False):
            logger.debug("_register_pool_eviction_callbacks: eviction not supported, skipping")
            return
        if not hasattr(faiss, "registerPoolEvictionPythonCallback"):
            logger.warning(
                "_register_pool_eviction_callbacks: Python callback bridge not available; "
                "rebuild Faiss Python bindings with python_pool_callbacks.h included"
            )
            return
        resources = getattr(self, "_gpu_resources", None) or []
        devices = getattr(self, "_gpu_device_ids", None) or []
        if not resources or not devices or len(resources) != len(devices):
            logger.debug("_register_pool_eviction_callbacks: mismatched resources/devices, skipping")
            return
        for res, dev in zip(resources, devices):
            if res is None:
                continue
            try:
                cb = self._make_pool_eviction_callback(dev)
                faiss.registerPoolEvictionPythonCallback(res, dev, cb)
                logger.info(
                    "Registered pool eviction callback for GPU %d", dev
                )
            except Exception as exc:
                logger.warning(
                    "Failed to register pool eviction callback for GPU %d: %s",
                    dev, exc,
                )

    def _make_pool_eviction_callback(self, device_id: int):
        """Factory for per-device pool eviction callback.

        The callback is invoked by C++ PreallocMemoryPool::chunkAwareEvict_()
        when shrink needs to free bytes. It repeatedly evicts the coldest IVF
        list until the requested amount is freed or no more candidates exist.

        NOTE: Fallback bulk eviction is used when _cluster_policy
        is None (i.e., eviction_policy is not configured) OR when activation
        stats are empty (no queries executed yet). In those cases we directly
        enumerate GPU-resident lists and evict them without policy guidance.
        This ensures shrink can always make progress and does not crash.

        **InfUMA Shrink Safety (T-3 / INV-SHRINK-* / INV-DEFER-*)**: the
        callback may be invoked either by (A) the search thread's own
        auto_fetch alloc (reader lock already held on this thread, no extra
        locking) or (B) a pollLoop / InfUMA thread with no Python lock
        (must acquire writer to serialize with search). We distinguish the
        two contexts via ``_current_thread_holds_search_reader()`` TLS
        (populated by the reader wrappers in ``search`` / ``batch_search``
        / ``AsyncBatchingController._process_batch``).
        """
        # Capture config snapshot for closure; FaissEnginConfig is immutable
        # after engine init.
        cfg = getattr(self, "config", None)
        timeout_s = float(getattr(cfg, "shrink_writer_timeout_s", 0.2))
        legacy = bool(getattr(cfg, "use_legacy_python_evict_callback", False))

        def _evict(bytes_needed: int) -> int:
            # INV-COMPAT-2: legacy path bypasses all T-3/T-4/T-5 logic.
            if legacy:
                return self._do_pool_evict(bytes_needed, device_id, protect_override=None)

            # Case A (INV-SHRINK-1): same thread already holds reader →
            # execute directly without acquiring writer (RWLock is
            # non-reentrant; self-upgrade would deadlock).
            if _current_thread_holds_search_reader():
                return self._do_pool_evict(
                    bytes_needed, device_id, protect_override=None,
                )

            # Case B (INV-SHRINK-2): pollLoop / maintenance thread.
            # Try to acquire writer with timeout to serialize with search.
            # timeout_s <= 0 means "defer immediately" (INV-COMPAT-3-style);
            # timeout_s is None/negative means "block forever" (legacy
            # behavior when use_legacy=True explicitly unsupported — we
            # still honor the value if someone sets shrink_writer_timeout_s
            # to None explicitly via attrs).
            use_timeout: Optional[float] = (
                timeout_s if timeout_s is not None and timeout_s >= 0 else None
            )
            with self._search_lock.writer(timeout_s=use_timeout) as acquired:
                if acquired:
                    return self._do_pool_evict(
                        bytes_needed, device_id, protect_override=None,
                    )
            # INV-DEFER-1: writer timed out → defer eviction; next
            # search's tail (_drain_pending_shrink) will retry.
            with self._pending_shrink_bytes_lock:
                prev = self._pending_shrink_bytes
                # INV-DEFER-3: mirror C++ std::max semantics.
                self._pending_shrink_bytes = max(prev, int(bytes_needed))
            logger.info(
                "Pool eviction for GPU %d deferred (writer timeout=%.2fs); "
                "pending_shrink_bytes=%d",
                device_id, timeout_s, self._pending_shrink_bytes,
            )
            return 0
        return _evict

    def _do_pool_evict(
        self,
        bytes_needed: int,
        device_id: int,
        protect_override: Optional["FrozenSet[int]"] = None,
    ) -> int:
        """Inner eviction loop.  Factored out of the closure so both the
        direct-execute and writer-acquired paths share the same body.

        INV-PROTECT-1,2 (T-5): caller may pass ``protect_override`` to
        snapshot ``policy._get_protect_set()`` once per shrink invocation
        and reuse it across the inner loop (V3 A1/A6 perf fix).
        """
        freed = 0
        attempts = 0
        max_attempts = getattr(self, "_eviction_max_attempts", 64)

        # INV-PROTECT-1: snapshot protect_set once if not provided by caller.
        if protect_override is None:
            policy = getattr(self, "_cluster_policy", None)
            if policy is not None and hasattr(policy, "_get_protect_set"):
                try:
                    protect_override = policy._get_protect_set()
                except Exception:
                    protect_override = None
            elif policy is not None and hasattr(policy, "_merged_protect_set"):
                try:
                    protect_override = policy._merged_protect_set()
                except Exception:
                    protect_override = None

        # Phase 1: try policy-driven eviction first
        while freed < bytes_needed and attempts < max_attempts:
            victim = self._evict_one_list(
                protected=set(),
                protect_override=protect_override,
            )
            if victim is None:
                break
            try:
                if hasattr(faiss, "get_list_data_sizes"):
                    sizes = faiss.get_list_data_sizes(self.index)
                    if 0 <= victim < len(sizes):
                        freed += int(sizes[victim])
                    else:
                        freed += 1
                else:
                    freed += 1
            except Exception:
                freed += 1
            attempts += 1

        # Phase 2: fallback bulk eviction if policy-driven made no progress
        if freed == 0 and bytes_needed > 0:
            try:
                freed += self._bulk_evict_gpu_resident_lists(
                    bytes_needed, aggressive=True
                )
            except Exception as exc:
                logger.warning(
                    "Pool eviction fallback bulk eviction failed for GPU %d: %s",
                    device_id, exc,
                )

        logger.info(
            "Pool eviction callback for GPU %d: freed %d bytes "
            "(requested %d, attempts %d)",
            device_id, freed, bytes_needed, attempts,
        )
        return freed

    def _drain_pending_shrink(self) -> int:
        """Drain any deferred shrink accumulated by Case B callbacks.

        INV-DEFER-2: called at the tail of search paths AFTER the reader
        context is released. If there is a non-zero pending amount, we
        acquire a writer with the same timeout and attempt to free it.
        Returns bytes freed (may be < pending if no candidates).
        """
        cfg = getattr(self, "config", None)
        if bool(getattr(cfg, "use_legacy_python_evict_callback", False)):
            return 0
        with self._pending_shrink_bytes_lock:
            pending = self._pending_shrink_bytes
            self._pending_shrink_bytes = 0
        if pending <= 0:
            return 0
        # Acquire writer (same timeout policy as the original deferred call)
        timeout_s = float(getattr(cfg, "shrink_writer_timeout_s", 0.2))
        use_timeout: Optional[float] = (
            timeout_s if timeout_s is not None and timeout_s >= 0 else None
        )
        # NOTE: drain runs on a search thread that has just released reader;
        # we are NOT holding reader here, so writer acquisition is safe.
        with self._search_lock.writer(timeout_s=use_timeout) as acquired:
            if not acquired:
                # Put back for the next search's drain (INV-DEFER-3 max-merge).
                with self._pending_shrink_bytes_lock:
                    self._pending_shrink_bytes = max(
                        self._pending_shrink_bytes, pending
                    )
                return 0
            # Devices: we don't track which device the pending is for; call
            # once per known device (Python list) and let the C++ pool decide.
            freed_total = 0
            try:
                devices = getattr(self, "_gpu_device_ids", None) or [0]
                # Distribute the pending across devices uniformly; the
                # chunk-aware policy will only free where needed.
                per_dev = max(1, pending // max(1, len(devices)))
                for dev in devices:
                    freed_total += self._do_pool_evict(
                        per_dev, int(dev), protect_override=None,
                    )
            except Exception as exc:
                logger.warning("_drain_pending_shrink error: %s", exc)
            return freed_total

    def _bulk_evict_gpu_resident_lists(
        self, bytes_needed: int, aggressive: bool = False
    ) -> int:
        """Bulk-evict GPU-resident IVF lists until bytes_needed is met.

        This is a fallback used when _cluster_policy is None (no eviction
        policy configured) OR when activation stats are empty. It enumerates
        all lists currently on GPU, sorts them by size (largest first) to
        minimize the number of evictions, and evicts them one by one.

        Args:
            bytes_needed: Target bytes to free.
            aggressive: If True, evict ALL GPU-resident lists regardless of
                bytes_needed. This is used during shrink to maximize freed
                space and prevent concurrent queries from re-loading data
                faster than we can evict.

        Returns:
            int: Total bytes actually freed.
        """
        if not hasattr(self, "index") or self.index is None:
            return 0
        idx = self.index

        # Determine nlist and which lists are on GPU
        try:
            if hasattr(idx, "nlist"):
                nlist = int(idx.nlist)
            else:
                # IndexShardsIVF: try first shard
                if hasattr(idx, "count") and hasattr(idx, "at") and idx.count() > 0:
                    shard = idx.at(0)
                    nlist = int(getattr(shard, "nlist", 0))
                else:
                    return 0
        except Exception:
            return 0

        if nlist <= 0:
            return 0

        # Get per-list sizes and evicted set
        sizes = None
        evicted_set = set()
        try:
            if hasattr(faiss, "get_list_data_sizes"):
                sizes = faiss.get_list_data_sizes(idx)
            if hasattr(faiss, "get_evicted_lists"):
                evicted_arr = faiss.get_evicted_lists(idx)
                evicted_set = set(int(x) for x in evicted_arr)
        except Exception:
            pass

        # Build list of (list_id, size) for GPU-resident lists
        candidates = []
        for lid in range(nlist):
            if lid in evicted_set:
                continue
            # Double-check with is_list_on_gpu if available
            try:
                if hasattr(faiss, "is_list_on_gpu") and not faiss.is_list_on_gpu(idx, lid):
                    continue
            except Exception:
                pass
            sz = int(sizes[lid]) if sizes is not None and lid < len(sizes) else 0
            candidates.append((lid, sz))

        if not candidates:
            logger.warning("_bulk_evict_gpu_resident_lists: no GPU-resident lists found")
            return 0

        # Sort by size descending (evict largest first to minimize count)
        candidates.sort(key=lambda x: x[1], reverse=True)

        freed = 0
        evicted_count = 0
        for lid, sz in candidates:
            if not aggressive and freed >= bytes_needed:
                break
            try:
                # NOTE: evict_ivf_lists returns reclaimed bytes.
                # Use the return value directly instead of sz, because
                # get_list_data_sizes may fail on IndexShardsIVF (sz=0).
                actual_freed = faiss.evict_ivf_lists(idx, lid)
                freed += int(actual_freed) if actual_freed is not None else (sz if sz > 0 else 1)
                evicted_count += 1
            except Exception:
                pass

        logger.info(
            "Bulk eviction fallback: evicted %d/%d lists, freed %d bytes "
            "(requested %d, aggressive=%s)",
            evicted_count, len(candidates), freed, bytes_needed, aggressive,
        )
        return freed

    def reinit(self, config):
        logger.debug(f"reinit: entry, index type = {type(self.index).__name__}")
        self.config = config
        self.topk = config.retrieval_topk
        self.batch_size = self.config.retrieval_batch_size
        self.larger_topk = config.larger_topk if config.larger_topk is not None else 20

        logger.info(f"Index type {self.index.__class__.__name__}")

        # Set nprobe: for IndexShardsIVF, set on each shard
        nprobe = self.config.nprobe if self.config.nprobe is not None else 16
        if hasattr(self.index, 'nprobe'):
            # Single-GPU or index with direct nprobe attribute
            self.index.nprobe = nprobe
        else:
            # Multi-GPU IndexShardsIVF: set nprobe on each shard
            shards = list(self._iter_gpu_ivf_shards())
            for shard in shards:
                if hasattr(shard, 'nprobe'):
                    shard.nprobe = nprobe

        self.idxs_cache = dict()
        self.request_dict = {}
        with self._gpu_list_source_lock:
            self._gpu_list_source.clear()
        with self._session_probe_history_lock:
            self._session_probe_history.clear()
            self._list_seen_sessions.clear()

        # NOTE: Extracted profiling counters to _reset_profiling_state() for clarity.
        self._reset_profiling_state()

        self.larger_topk = config.larger_topk if config.larger_topk is not None else 20
        logger.info(f"[Reordering setup]: topk as {self.topk} larger_topk as {self.larger_topk}")

        # NOTE: Cache eviction support check once per reinit to avoid repeated
        # attribute scanning on every evict/load call.
        self._gpu_eviction_supported = self._supports_gpu_eviction()
        logger.debug(f"reinit: _gpu_eviction_supported = {self._gpu_eviction_supported}")

        self._init_eviction_policy(config)
        # Configure GPU-side behavior (miss policy, memory hints)
        self._configure_gpu_miss_policy(config)
        self._apply_cpu_offload_fastpath_flag(config, self.index)
        self._apply_cpu_offload_experiment_flags(config, self.index)
        self._configure_gpu_memory_policy(config)

        # Backend-driven cluster stats / policy state.
        self._cluster_stats_last_snapshot: Dict[int, Dict[str, int]] = {}
        self._cluster_stats_last_update_ts: float = 0.0
        # NOTE: Phase 2: per-session IVF activation footprint.
        # Created lazily by _ensure_session_footprint when a session-aware
        # cluster policy is configured. Default None — graceful degradation.
        self._session_footprint = None
        # NOTE: Session-Aware V3: global cluster popularity (A1)
        # + session clustering registry (A6). Both are None by default so any
        # path that checks ``getattr(self, '_global_popularity', None) is not None``
        # graceful-degrades (INV-A1-1 / INV-A6-1).
        self._global_popularity = None
        self._session_cluster_registry = None
        self._hint_weight = None  # allocated lazily by _ensure_hint_weight_state
        # NOTE: InfUMA Shrink Safety: deferred-eviction bookkeeping.
        # pollLoop-triggered shrink that cannot acquire writer in time records
        # bytes_needed here; the next _batch_search_preencoded tail drains it.
        # We mirror the C++ pendingShrinkBytes_.store(max(prev, bytesNeeded))
        # semantics (INV-DEFER-3).
        self._pending_shrink_bytes: int = 0
        self._pending_shrink_bytes_lock = threading.Lock()
        # Honor feature flags (does nothing if flag is off)
        self._ensure_global_popularity(config)
        self._ensure_session_cluster_registry(config)
        self._cluster_policy = self._build_cluster_policy(config)

        # NOTE: (literag) Optional persisted IVF shard map override.
        self._maybe_load_vectorliterag_imap(config)

        # Optionally preload IVF lists to GPU based on configured strategy.
        self._initialize_gpu_ivf_lists(config)
        self._sync_residency_sources_from_index("initial_placement")

        # NOTE: Register pool eviction callbacks after GPU index
        # is fully initialized and IVF lists are loaded.
        self._register_pool_eviction_callbacks()

        # T-8: after pinning (done by _initialize_gpu_ivf_lists → T-5) refresh
        # the MUB cache so the subsequent publish pushes the bound INCLUDING
        # pinned bytes. No-op if nothing was pinned (preserves INV-PIN-8
        # zero-regression).
        self._refresh_mub_cache_with_pinned()

        # T-2: re-publish MUB after reinit. After T-8 refresh the cache now
        # reflects pinned contribution (INV-PIN-1), so the re-push delivers
        # the final MUB to both C++ upperBound_ (clamp) and MemInfo SHM
        # offset 64 (portable MOCI budget-domain observability).
        self._publish_expand_upper_bound()

        # Print initialization statistics
        logger.debug("reinit: calling _print_initialization_stats()")
        self._print_initialization_stats()

        # NOTE: HedraRAG: plugin adapter is rebuilt on every reinit so config toggles
        # stay local to the opt-in path and never leak into the default search path.
        self._heterag_adapter = self._build_heterag_adapter(config)

        # NOTE: (literag) Optional retrieval plugins are rebuilt on every reinit.
        # This keeps toggles local to opt-in paths and avoids leaking behavior.
        self._vectorliterag_adapter = self._build_vectorliterag_adapter(config)

        # NOTE: InfUMA-integrated scheduling adapter ("ours" strategy).
        # Built using unified scheduling_strategy selector with legacy compatibility.
        self._ours_adapter = self._build_ours_adapter(config)

    def _build_ours_adapter(self, config: FaissEnginConfig) -> Optional[Any]:
        """# NOTE: Build InfUMA-integrated scheduling adapter."""
        from .scheduling import resolve_strategy_from_legacy, validate_scheduling_strategy

        # Resolve strategy from unified field or legacy flags
        strategy = resolve_strategy_from_legacy(config)
        strategy = validate_scheduling_strategy(strategy)

        # Only build for "ours" strategy
        if strategy != "ours":
            return None

        # Validate prerequisites
        if not self._gpu_eviction_supported:
            raise EngineError(
                "ours strategy requires GPU IVF eviction support "
                "(enable gpu_enabled=true with IVF index)"
            )
        if not hasattr(self.index, "quantizer"):
            raise EngineError("ours strategy requires an IVF index exposing quantizer")
        if hasattr(self.index, "count") and not hasattr(self.index, "search_preassigned"):
            shards = list(self._iter_gpu_ivf_shards())
            if not shards:
                raise EngineError("ours strategy multi-GPU requires GPU IVF shards")
            for s in shards:
                if not hasattr(s, "search_preassigned"):
                    raise EngineError(
                        f"ours strategy requires every shard "
                        f"({type(s).__name__}) to expose search_preassigned"
                    )
        elif not hasattr(self.index, "search_preassigned"):
            raise EngineError("ours strategy requires index.search_preassigned")
        if bool(getattr(config, "return_embedding", False)):
            raise EngineError("ours strategy requires return_embedding=False")

        # Import ours module (lazy to avoid circular imports)
        from ..ours import OursConfig, OursSearchAdapter

        ours_config = OursConfig(
            nprobe_minibatch=int(getattr(config, "ours_nprobe_minibatch", 0)),
            reorder_enabled=bool(getattr(config, "ours_reorder_enabled", True)),
            ipc_enabled=bool(getattr(config, "ours_ipc_enabled", True)),
            history_max_entries=int(getattr(config, "ours_history_max_entries", 2048)),
            residency_tracking_enabled=bool(
                getattr(config, "ours_residency_tracking_enabled", True)
            ),
            dispatcher_callback=getattr(config, "ours_dispatcher_callback", None),
        )

        try:
            ours_config.validate(int(getattr(config, "nprobe", 0)))
        except ValueError as exc:
            raise EngineError(str(exc)) from exc

        return OursSearchAdapter(self, ours_config)

    def get_ours_stats(self) -> Dict[str, Any]:
        """# NOTE: Return ours adapter stats for audits."""
        if self._ours_adapter is None:
            return {}
        return self._ours_adapter.get_stats()

    def _build_heterag_adapter(self, config: FaissEnginConfig) -> Optional[HeteragSearchAdapter]:
        """# HedraRAG: build the opt-in faithful upstream-baseline adapter.

        NOTE: (refactor 2026-05-02) Stripped of residency policy / dispatcher
        speculative-correction events / 6-level history key. CPU/GPU split
        requires engine._cpu_index plus GPU IVF index with eviction support
        (faiss.get_evicted_lists). Static onloading is not driven by the
        adapter; configure gpu_ivf_placement_strategy="frequency" instead.

        NOTE: (refactor 2026-05-09 — Part A multi-GPU fan-out) Preconditions
        re-aligned with the adapter's REAL dependencies (INV-HET-MG-1/2):
          - `self.index` only needs `.quantizer` (shared coarse quantizer;
            IndexShardsIVF provides it via Level1Quantizer inheritance, CPU
            IndexIVFFlat and GpuIndexIVFFlat both expose it too).
          - The adapter's GPU path uses standard `search_preassigned` on the
            per-shard index (GpuIndexIVFFlat) or on `self.index` directly
            (single-GPU / CPU-only). `search_preassigned_heterag_nprobe` is
            NOT required — it doesn't exist on GpuIndexIVFFlat (GpuIndexIVF
            deliberately does not inherit from IndexIVF, see
            GpuIndexIVF.h:40) and the adapter now handles heap continuation
            externally via `merge_topk_streams`.
          - CPU fallback uses `engine._cpu_index.search_preassigned` (this
            the one we read once from disk at startup).
        """
        if not bool(getattr(config, "heterag_enabled", False)):
            return None
        if bool(getattr(config, "return_embedding", False)):
            raise EngineError("heterag_enabled requires return_embedding=False")
        if not hasattr(self.index, "quantizer"):
            raise EngineError("heterag_enabled requires an IVF index exposing quantizer")

        # INV-HET-MG-1: one of three shapes must hold.
        shards = list(self._iter_gpu_ivf_shards())
        if shards:
            # Multi-GPU: IndexShardsIVF with per-shard GpuIndexIVFFlat.
            if not getattr(self, "_list_to_shard", None):
                raise EngineError(
                    "heterag_enabled on multi-GPU requires engine._list_to_shard "
                    "(populated by build_sharded_ivfflat_cpu_offload_index). "
                    "Use gpu_miss_policy=cpu_offload or auto_fetch."
                )
            for sid, shard in enumerate(shards):
                if not hasattr(shard, "search_preassigned"):
                    raise EngineError(
                        f"heterag_enabled: multi-GPU shard {sid} "
                        f"({type(shard).__name__}) lacks search_preassigned"
                    )
        else:
            # Single-GPU or CPU-only: self.index handles search_preassigned.
            if not hasattr(self.index, "search_preassigned"):
                raise EngineError(
                    "heterag_enabled on single-GPU/CPU requires "
                    "self.index.search_preassigned"
                )

        cpu_gpu_split_enabled = bool(
            getattr(config, "heterag_cpu_gpu_split_enabled", True)
        )
        if cpu_gpu_split_enabled and not self._gpu_eviction_supported:
            raise EngineError(
                "heterag_cpu_gpu_split_enabled=True requires GPU IVF eviction support "
                "(faiss.get_evicted_lists)"
            )

        dispatcher_callback = getattr(config, "heterag_dispatcher_callback", None)
        if dispatcher_callback is not None and not callable(dispatcher_callback):
            raise EngineError("heterag_dispatcher_callback must be callable")

        heterag_config = HeteragConfig(
            nprobe_minibatch=int(getattr(config, "heterag_nprobe_minibatch", 0)),
            reorder_enabled=bool(getattr(config, "heterag_reorder_enabled", True)),
            history_max_entries=int(getattr(config, "heterag_history_max_entries", 2048)),
            cpu_gpu_split_enabled=cpu_gpu_split_enabled,
            spec_total_size=int(getattr(config, "heterag_spec_total_size", 0)),
            dispatcher_callback=dispatcher_callback,
        )
        try:
            heterag_config.validate(int(getattr(config, "nprobe", 0)))
        except ValueError as exc:
            raise EngineError(str(exc)) from exc
        return HeteragSearchAdapter(self, heterag_config)

    def get_heterag_stats(self) -> Dict[str, Any]:
        """# HedraRAG: return adapter stats for audits and ablations."""
        if self._heterag_adapter is None:
            return {}
        return self._heterag_adapter.get_stats()

    def _unwrap_ivf_base_index(self, index: Any) -> Any:
        current = index
        visited: set[int] = set()
        while current is not None and hasattr(current, "index"):
            marker = id(current)
            if marker in visited:
                break
            visited.add(marker)
            try:
                nested = getattr(current, "index")
            except Exception:
                break
            if nested is None:
                break
            try:
                current = faiss.downcast_index(nested)
            except Exception:
                current = nested
        return current

    # NOTE: (literag) Phase-2 path is IVF-Flat-first; non-IVF-Flat must fail fast.
    def _is_vectorliterag_ivf_flat_compatible(self) -> bool:
        candidates: List[Any] = []
        if getattr(self, "_cpu_index", None) is not None:
            candidates.append(self._cpu_index)
        if getattr(self, "index", None) is not None:
            candidates.append(self.index)
        for candidate in candidates:
            try:
                downcasted = faiss.downcast_index(candidate)
            except Exception:
                downcasted = candidate
            base = self._unwrap_ivf_base_index(downcasted)
            type_name = type(base).__name__
            if "IVFFlat" in type_name:
                return True
        return False

    def _resolve_vectorliterag_nlist(self) -> Optional[int]:
        for candidate in (getattr(self, "_cpu_index", None), getattr(self, "index", None)):
            if candidate is None:
                continue
            try:
                nlist = int(getattr(candidate, "nlist", 0))
            except Exception:
                continue
            if nlist > 0:
                return nlist
        shards = list(self._iter_gpu_ivf_shards())
        if not shards:
            return None
        try:
            nlist = int(getattr(shards[0], "nlist", 0))
        except Exception:
            return None
        return nlist if nlist > 0 else None

    # NOTE: (literag) Load upstream-format .imap (binary triplet) when configured.
    def _maybe_load_vectorliterag_imap(self, config: FaissEnginConfig) -> None:
        raw_path = str(getattr(config, "vectorliterag_imap_path", "") or "").strip()
        if not raw_path:
            return
        artifact_path = Path(raw_path).expanduser()
        from ..literag import derive_list_ids_per_shard, load_imap_triplets
        try:
            partition = load_imap_triplets(artifact_path)
        except Exception as exc:
            raise EngineError(
                f"failed to load vectorliterag .imap at {artifact_path}"
            ) from exc

        expected_nlist = self._resolve_vectorliterag_nlist()
        artifact_nlist = int(partition.get("nlist", 0))
        if expected_nlist is not None and artifact_nlist != expected_nlist:
            raise EngineError(
                "vectorliterag .imap nlist mismatch: "
                f"artifact={artifact_nlist}, index={expected_nlist}"
            )

        num_shards = int(partition.get("num_shards", 0))
        runtime_shards = list(self._iter_gpu_ivf_shards())
        if runtime_shards and num_shards != len(runtime_shards):
            raise EngineError(
                "vectorliterag .imap shard count mismatch: "
                f"artifact={num_shards}, runtime={len(runtime_shards)}"
            )
        if not runtime_shards and num_shards > 1:
            raise EngineError(
                "vectorliterag .imap requires num_shards <= 1 "
                "when runtime index is not sharded"
            )

        self._list_to_shard = [int(x) for x in partition["list_to_shard"]]
        # Derive list_ids_per_shard for legacy callers (skip CPU-fallback entries).
        self._list_ids_per_shard = derive_list_ids_per_shard(
            self._list_to_shard, num_shards,
        )

        # Push to C++ side only when no CPU fallback entries (-1 not supported by
        # setListToShardMapping). With -1 entries we keep routing in Python only.
        has_cpu_fallback = any(int(x) < 0 for x in self._list_to_shard)
        if not has_cpu_fallback and hasattr(self.index, "setListToShardMapping"):
            if not hasattr(faiss, "Int32Vector"):
                raise EngineError(
                    "vectorliterag .imap requires faiss.Int32Vector support"
                )
            v_map = faiss.Int32Vector()
            for owner in self._list_to_shard:
                v_map.push_back(int(owner))
            try:
                self.index.setListToShardMapping(v_map)
            except Exception as exc:
                raise EngineError(
                    "failed to apply vectorliterag setListToShardMapping"
                ) from exc

    # NOTE: (literag) Build the opt-in VectorLiteRAG-equivalent staged adapter.
    def _build_vectorliterag_adapter(
        self, config: FaissEnginConfig
    ) -> Optional[LiteragSearchAdapter]:
        if not bool(getattr(config, "vectorliterag_enabled", False)):
            return None
        if bool(getattr(config, "heterag_enabled", False)):
            raise EngineError("vectorliterag_enabled and heterag_enabled are mutually exclusive")
        if bool(getattr(config, "return_embedding", False)):
            raise EngineError("vectorliterag_enabled requires return_embedding=False")
        if not hasattr(self.index, "quantizer"):
            raise EngineError("vectorliterag_enabled requires an IVF index exposing quantizer")
        if hasattr(self.index, "count") and not hasattr(self.index, "search_preassigned"):
            shards = list(self._iter_gpu_ivf_shards())
            if not shards:
                raise EngineError(
                    "vectorliterag_enabled multi-GPU requires GPU IVF shards"
                )
            for s in shards:
                if not hasattr(s, "search_preassigned"):
                    raise EngineError(
                        f"vectorliterag_enabled requires every shard "
                        f"({type(s).__name__}) to expose search_preassigned"
                    )
        elif not hasattr(self.index, "search_preassigned"):
            raise EngineError("vectorliterag_enabled requires index.search_preassigned")
        ivf_flat_only = bool(getattr(config, "vectorliterag_ivf_flat_only", True))
        if ivf_flat_only and not self._is_vectorliterag_ivf_flat_compatible():
            raise EngineError(
                "vectorliterag_ivf_flat_only=True requires an IVF-Flat index"
            )

        dispatcher_callback = getattr(config, "vectorliterag_dispatcher_callback", None)
        if dispatcher_callback is not None and not callable(dispatcher_callback):
            raise EngineError("vectorliterag_dispatcher_callback must be callable")

        literag_config = LiteragConfig(
            enabled=True,
            nprobe_minibatch=int(getattr(config, "vectorliterag_nprobe_minibatch", 0)),
            ivf_flat_only=ivf_flat_only,
            swap_stats_enabled=bool(getattr(config, "vectorliterag_swap_stats_enabled", True)),
            dispatcher_enabled=bool(
                getattr(config, "vectorliterag_dispatcher_enabled", False)
            ),
            dispatcher_callback=dispatcher_callback,
            slo_target_ms=float(getattr(config, "vectorliterag_slo_target_ms", 100.0)),
            slo_attainment_threshold=float(
                getattr(config, "vectorliterag_slo_attainment_threshold", 0.9)
            ),
            repartition_interval=int(
                getattr(config, "vectorliterag_repartition_interval", 1000)
            ),
            repartition_output_path=getattr(
                config, "vectorliterag_repartition_output_path", None
            ),
            repartition_gpu_fill_ratio=float(
                getattr(config, "vectorliterag_repartition_gpu_fill_ratio", 0.5)
            ),
        )
        try:
            literag_config.validate(
                int(getattr(config, "nprobe", 0)),
                gpu_eviction_supported=self._gpu_eviction_supported,
            )
        except ValueError as exc:
            raise EngineError(str(exc)) from exc
        return LiteragSearchAdapter(self, literag_config)

    def get_vectorliterag_stats(self) -> Dict[str, Any]:
        """# NOTE: (literag) Return adapter stats for audits and ablations."""
        if self._vectorliterag_adapter is None:
            return {}
        return self._vectorliterag_adapter.get_stats()

    # NOTE: (literag) Collect current IVF residency summary for swap audits.
    def _vectorliterag_collect_residency_stats(self) -> Dict[str, int]:
        if not hasattr(faiss, "get_evicted_lists"):
            return {}
        shards = list(self._iter_gpu_ivf_shards())
        stats = {
            "total_lists": 0,
            "on_gpu_lists": 0,
            "off_gpu_lists": 0,
            "off_gpu_bytes": 0,
        }

        if shards and self._list_ids_per_shard:
            for shard_id, shard in enumerate(shards):
                owned_ids = (
                    self._list_ids_per_shard[shard_id]
                    if shard_id < len(self._list_ids_per_shard)
                    else []
                )
                if not owned_ids:
                    continue
                owned_set = set(owned_ids)
                stats["total_lists"] += len(owned_ids)
                evicted = [int(x) for x in faiss.get_evicted_lists(shard) if int(x) in owned_set]
                stats["off_gpu_lists"] += len(evicted)
                stats["on_gpu_lists"] += len(owned_ids) - len(evicted)
                if hasattr(faiss, "get_list_data_sizes"):
                    sizes = faiss.get_list_data_sizes(shard)
                    for lid in evicted:
                        if 0 <= lid < len(sizes):
                            stats["off_gpu_bytes"] += int(sizes[lid])
            return stats

        if not hasattr(self.index, "nlist"):
            return {}
        nlist = int(getattr(self.index, "nlist", 0))
        evicted = [int(x) for x in faiss.get_evicted_lists(self.index)]
        stats["total_lists"] = nlist
        stats["off_gpu_lists"] = len(evicted)
        stats["on_gpu_lists"] = max(nlist - len(evicted), 0)
        if hasattr(faiss, "get_list_data_sizes"):
            sizes = faiss.get_list_data_sizes(self.index)
            for lid in evicted:
                if 0 <= lid < len(sizes):
                    stats["off_gpu_bytes"] += int(sizes[lid])
        return stats

    # NOTE: Separated profiling/stats counters from operational reinit().
    # All research instrumentation state is initialized here.
    def _reset_profiling_state(self) -> None:
        # count when new centroid dist increases, the closest distance also increases.
        self.total_iter_clusters = 0
        self.total_overlap_clusters = 0
        self.total_far_clusters = 0
        self.total_far_dist = 0

        # the largest cluster which the topk document is in
        self.largest_cluster_ranking = []
        self.overlapped_rate = []
        self.overlapped_rate_top20 = []

        # document similarity search
        self.answer_in_doc_search = 0
        self.answer_in_doc_search_list = []
        self.all_answer_in_doc = 0
        self.all_answer_in_doc_list = []

        # old query similarity search
        self.answer_in_old_query_search = 0
        self.answer_in_old_query_search_list = []
        self.answer_not_in_old_query_search_list = []

        # answer in both search
        self.answer_in_both = 0

        # old query total search
        self.total_repeat_search = 0

        # time profile
        self.latency = []
        self.finished_requests = 0
        self.request_batch_size = 0
        self.in_old_centroid_but_not_in_local_buffer = 0
        self.in_old_centroid_and_in_local_buffer = 0
        self.in_old_centroid_top20_but_not_in_local_buffer = 0
        self.in_old_centroid_top20_and_in_local_buffer = 0

        self.in_old_hit_centroid_top20 = 0
        self.in_old_centroid_set = 0
        self.in_old_hit_centroid_top20_list = []
        self.in_old_centroid_set_list = []

        # test multi-request skewness
        self.skewness_dict = {i: 0 for i in range(self.index.nlist)}

        # profile document dist
        self.top1 = []
        self.top5 = []
        self.top20 = []

        # profile early termination
        self.old_termination_point = []
        self.new_termination_point = []
        self.new_termination_point2 = []
        self.new_termination_point3 = []

    def _init_eviction_policy(self, config) -> None:
        policy = getattr(config, "eviction_policy", None)
        if policy is None or str(policy).strip().lower() in {"", "none", "disabled"}:
            self._eviction_enabled = False
            self._eviction_tracker = None
            self._eviction_max_attempts = 0
            return
        if not self._gpu_eviction_supported:
            raise EvictionPolicyError(
                "eviction policy requires a GPU IVF index with "
                "evict/load/list APIs available"
            )

        self._eviction_enabled = True
        self._eviction_tracker = None  # Python tracker removed; C++ stats used
        self._eviction_max_attempts = int(
            getattr(config, "eviction_max_attempts", 64)
        )
        if self._eviction_max_attempts <= 0:
            raise EvictionPolicyError("eviction_max_attempts must be > 0")

        # Map Python eviction_policy to C++ PoolEvictionStrategy
        policy_norm = str(policy).strip().lower()
        _strategy_map = {"lru": 1, "fifo": 1, "lfu": 2}
        if policy_norm not in _strategy_map:
            raise EvictionPolicyError(
                f"unsupported eviction policy: {policy}. Use 'lru', 'lfu', or 'fifo'"
            )
        cpp_strategy = _strategy_map[policy_norm]
        if policy_norm == "fifo":
            warnings.warn(
                "eviction_policy='fifo' mapped to C++ LRU "
                "(FIFO not natively supported in C++ PoolEvictionStrategy)",
                stacklevel=2,
            )
        any_shard = False
        for shard in self._iter_gpu_ivf_shards():
            any_shard = True
            shard.setPoolEvictionStrategy(cpp_strategy)
        if not any_shard:
            self.index.setPoolEvictionStrategy(cpp_strategy)

    def _configure_gpu_miss_policy(self, config) -> None:
        """Configure GPU IVF list miss policy if supported by the index."""
        policy = getattr(config, "gpu_miss_policy", None)
        if policy is None:
            return

        policy_norm = str(policy).strip().lower()
        if policy_norm == "":
            return

        # setMissPolicy exists on GpuIndexIVFFlat, but not on IndexShardsIVF.
        # For sharded multi-GPU, propagate the policy to each shard.
        has_direct = hasattr(self.index, "setMissPolicy")
        shards = list(self._iter_gpu_ivf_shards())
        if not has_direct and not shards:
            # Silently skip if index is not GPU-backed (e.g., CPU-only mode)
            logger.debug(
                "gpu_miss_policy='%s' ignored: index is not GPU-backed", policy
            )
            return

        mapping = {
            "error": 0,
            "auto_fetch": 1,
            "autofetch": 1,
            "cpu_offload": 2,
            "cpuoffload": 2,
        }
        if policy_norm not in mapping:
            raise EngineError(f"unsupported gpu_miss_policy: {policy!r}")

        try:
            # Enum is represented as an integer in Python bindings.
            if has_direct:
                self.index.setMissPolicy(mapping[policy_norm])
            else:
                for shard in shards:
                    shard.setMissPolicy(mapping[policy_norm])
        except Exception as exc:
            raise EngineError("failed to set GPU IVF miss policy") from exc

        # Optional no-copy eviction toggle (default: enabled).
        use_no_copy = bool(getattr(config, "gpu_no_copy_evict", True))
        if use_no_copy and hasattr(faiss, "set_no_copy_evict"):
            try:
                if shards:
                    for shard in shards:
                        faiss.set_no_copy_evict(shard, True)
                else:
                    faiss.set_no_copy_evict(self.index, True)
            except Exception as exc:
                raise EngineError(
                    "failed to enable GPU no-copy eviction"
                ) from exc

    def _configure_gpu_memory_policy(self, config) -> None:
        """Configure high-level GPU memory policy hints.

        Currently we implement a lightweight dynamic watermark policy based on the
        fraction of IVF lists resident on GPU. This avoids needing exact byte
        accounting while still providing a coarse control knob. The high watermark
        is interpreted as the maximum allowed fraction of IVF lists on GPU, so
        that the remaining capacity in the GPU memory pool can be reserved for
        auto-fetch traffic and transient loads.
        """
        policy = getattr(config, "gpu_memory_policy", "none")
        policy_norm = str(policy).strip().lower()
        self._gpu_memory_policy = policy_norm

        self._gpu_watermark_high = float(getattr(config, "gpu_watermark_high", 0.0))

        if policy_norm == "dynamic_watermark":
            if self._gpu_watermark_high <= 0.0 or self._gpu_watermark_high > 1.0:
                raise EngineError(
                    "gpu_memory_policy='dynamic_watermark' requires "
                    "0.0 < gpu_watermark_high <= 1.0"
                )
        elif policy_norm in {"none", "", "disabled"}:
            self._gpu_memory_policy = "none"
        elif policy_norm == "static_topk":
            # NOTE: static_topk is not yet implemented. Use
            # gpu_ivf_placement_strategy instead for explicit preloading control.
            warnings.warn(
                "gpu_memory_policy='static_topk' is not implemented; "
                "use gpu_ivf_placement_strategy config for preloading control.",
                stacklevel=2,
            )
            self._gpu_memory_policy = "static_topk"
        else:
            raise EngineError(f"unsupported gpu_memory_policy: {policy!r}")

    def _iter_gpu_ivf_shards(self):
        """
        Yield concrete GPU IVF shard indices if self.index is a multi-index
        container (e.g., IndexShardsIVF). Returns an empty iterator otherwise.
        """
        idx = getattr(self, "index", None)
        if idx is None:
            return iter(())

        if not (hasattr(idx, "count") and hasattr(idx, "at")):
            return iter(())

        try:
            n = int(idx.count())
        except Exception as e:
            logger.debug("_iter_gpu_ivf_shards: idx.count() failed: %s", e)
            return iter(())

        def _gen():
            for i in range(n):
                try:
                    shard = faiss.downcast_index(idx.at(i))
                except Exception as e:
                    logger.debug("_iter_gpu_ivf_shards: downcast shard %d failed: %s", i, e)
                    continue
                # We only care about shards that look like GPU IVF list indices.
                if hasattr(shard, "setMissPolicy") or hasattr(shard, "evictCentroidToCpu"):
                    yield shard

        return _gen()

    def _supports_gpu_eviction(self) -> bool:
        logger.debug(f"_supports_gpu_eviction: index type = {type(self.index).__name__}")

        # Single GPU case: check index directly
        single_gpu_attrs = (
            hasattr(self.index, "isListOnGpu")
            and hasattr(self.index, "loadCentroidToGpu")
            and hasattr(self.index, "evictCentroidToCpu")
            and hasattr(self.index, "quantizer")
            and hasattr(faiss, "load_ivf_lists")
            and hasattr(faiss, "evict_ivf_lists")
            and hasattr(faiss, "is_list_on_gpu")
        )
        logger.debug(f"_supports_gpu_eviction: single-GPU eviction support = {single_gpu_attrs}")
        logger.debug(f"  isListOnGpu={hasattr(self.index, 'isListOnGpu')}")
        logger.debug(f"  loadCentroidToGpu={hasattr(self.index, 'loadCentroidToGpu')}")
        logger.debug(f"  evictCentroidToCpu={hasattr(self.index, 'evictCentroidToCpu')}")
        if single_gpu_attrs:
            return True

        # Multi-GPU shard case: check underlying shards
        shards = list(self._iter_gpu_ivf_shards())
        logger.debug(f"_supports_gpu_eviction: shards count = {len(shards)}")

        if shards:
            first_shard = shards[0]
            logger.debug(f"_supports_gpu_eviction: first shard type = {type(first_shard).__name__}")
            logger.debug(f"  shard.isListOnGpu={hasattr(first_shard, 'isListOnGpu')}")
            logger.debug(f"  shard.loadCentroidToGpu={hasattr(first_shard, 'loadCentroidToGpu')}")
            logger.debug(f"  shard.evictCentroidToCpu={hasattr(first_shard, 'evictCentroidToCpu')}")
            result = (
                hasattr(first_shard, "isListOnGpu")
                and hasattr(first_shard, "loadCentroidToGpu")
                and hasattr(first_shard, "evictCentroidToCpu")
                and hasattr(first_shard, "quantizer")
                and hasattr(faiss, "load_ivf_lists")
                and hasattr(faiss, "evict_ivf_lists")
                and hasattr(faiss, "is_list_on_gpu")
            )
            logger.debug(f"_supports_gpu_eviction: shard eviction support = {result}")
            return result

        logger.debug("_supports_gpu_eviction: returning False (no single-GPU, no shards)")
        return False

    def _build_cluster_policy(self, config) -> Optional[object]:
        """Instantiate a backend-driven cluster policy if configured.

        Auto-derives from eviction_policy when cluster_policy_type is not set.
        ``session_aware_lru`` / ``session_aware_lfu`` wrap the corresponding
        base policy with SessionAwareEvictionPolicy, lazily creating
        ``self._session_footprint`` for the controller to feed signal into.
        """
        policy_type = str(
            getattr(config, "cluster_policy_type", "") or ""
        ).strip().lower()
        if policy_type in {"", "none", "disabled"}:
            # Auto-derive from eviction_policy
            eviction = str(
                getattr(config, "eviction_policy", "") or ""
            ).strip().lower()
            # NOTE: Debug log to diagnose why policy is None
            logger.info(
                "_build_cluster_policy: cluster_policy_type='%s', eviction_policy='%s'",
                policy_type, eviction,
            )
            if eviction in {"lru", "fifo"}:
                policy_type = "backend_lru"
            elif eviction == "lfu":
                policy_type = "backend_lfu"
            else:
                logger.warning(
                    "_build_cluster_policy: no valid eviction_policy configured "
                    "(expected 'lru', 'fifo', or 'lfu', got '%s'). "
                    "Pool shrink will use fallback bulk eviction.",
                    eviction,
                )
                return None
        if policy_type == "backend_lfu":
            return _BackendLfuPolicy()
        if policy_type == "backend_lru":
            return _BackendLruPolicy()
        if policy_type in {"session_aware_lru", "session_aware_lfu"}:
            footprint = self._ensure_session_footprint(config)
            base = (
                _BackendLruPolicy()
                if policy_type == "session_aware_lru"
                else _BackendLfuPolicy()
            )
            # V3: inject optional A1 / A6 handles (None if flags off).
            return SessionAwareEvictionPolicy(
                base,
                footprint,
                global_popularity=getattr(self, "_global_popularity", None),
                session_cluster_registry=getattr(
                    self, "_session_cluster_registry", None
                ),
            )
        if policy_type in {"unified_score", "session_aware_unified_score"}:
            # A5: ensure hint_weight state is allocated for this engine.
            self._ensure_hint_weight_state()
            footprint = self._ensure_session_footprint(config)
            # Pull V weights + apply stack-aware auto-bump.
            usp = getattr(config, "unified_score_params", None) or {}
            alpha = float(usp.get("alpha_lfu", 0.4))
            beta = float(usp.get("beta_protect", 0.4))
            gamma = float(usp.get("gamma_hint", 0.2))
            a1_on = bool(getattr(config, "enable_cross_session_hot", False))
            a6_on = bool(getattr(config, "enable_session_clustering", False))
            if a1_on or a6_on:
                # INV-STACK-1: when |protect| balloons, lift LFU weight, shrink
                # protect weight to avoid V3-observed stack negative interaction.
                new_alpha = max(alpha, 0.6)
                new_beta = min(beta, 0.2)
                if new_alpha != alpha or new_beta != beta:
                    logger.info(
                        "[A5 auto-stack] V-score weights bumped: "
                        "α %.2f→%.2f, β %.2f→%.2f (A1=%s, A6=%s)",
                        alpha, new_alpha, beta, new_beta, a1_on, a6_on,
                    )
                    alpha, beta = new_alpha, new_beta

            def _hint_get(lid: int) -> float:
                hw = getattr(self, "_hint_weight", None)
                if not hw:
                    return 0.0
                return float(hw.get(int(lid), 0.0))

            if policy_type == "unified_score":
                return _UnifiedScorePolicy(
                    footprint=footprint,
                    global_popularity=getattr(self, "_global_popularity", None),
                    session_cluster_registry=getattr(
                        self, "_session_cluster_registry", None
                    ),
                    hint_weight_getter=_hint_get,
                    alpha_lfu=alpha,
                    beta_protect=beta,
                    gamma_hint=gamma,
                )
            # "session_aware_unified_score"
            return _SessionAwareUnifiedScorePolicy(
                footprint=footprint,
                global_popularity=getattr(self, "_global_popularity", None),
                session_cluster_registry=getattr(
                    self, "_session_cluster_registry", None
                ),
                hint_weight_getter=_hint_get,
                alpha_lfu=alpha,
                beta_protect=beta,
                gamma_hint=gamma,
            )
        raise EvictionPolicyError(
            f"unsupported cluster_policy_type: {policy_type!r}"
        )

    def _ensure_session_footprint(self, config) -> "SessionClusterFootprint":
        existing = getattr(self, "_session_footprint", None)
        if existing is not None:
            return existing
        params = getattr(config, "session_footprint_params", None) or {}
        fp = SessionClusterFootprint(
            ewma_alpha=float(params.get("ewma_alpha", 0.3)),
            idle_timeout_s=float(params.get("idle_timeout_s", 60.0)),
            top_k_per_session=int(params.get("top_k_per_session", 32)),
        )
        self._session_footprint = fp
        return fp

    # NOTE: Session-Aware V3 init helpers. Each returns None when
    # the corresponding feature flag is off (INV-A1-1 / INV-A6-1).  Called once
    # from __init__ after config is validated; the returned handle (or None)
    # is stored on ``self._global_popularity`` / ``self._session_cluster_registry``
    # and later injected into SessionAwareEvictionPolicy via _build_cluster_policy.
    def _ensure_global_popularity(self, config):
        """Construct GlobalClusterPopularity if enable_cross_session_hot is on.

        Returns None otherwise → zero-behavior-change guarantee (INV-A1-1).
        """
        existing = getattr(self, "_global_popularity", None)
        if existing is not None:
            return existing
        if not bool(getattr(config, "enable_cross_session_hot", False)):
            self._global_popularity = None
            return None
        from .global_popularity import GlobalClusterPopularity
        params = getattr(config, "global_popularity_params", None) or {}
        gp = GlobalClusterPopularity(
            decay=float(params.get("decay", 0.95)),
            refresh_interval=int(params.get("refresh_interval", 50)),
            hot_percentile=float(params.get("hot_percentile", 0.90)),
            prune_below=float(params.get("prune_below", 0.1)),
        )
        self._global_popularity = gp
        return gp

    def _ensure_session_cluster_registry(self, config):
        """Construct SessionClusterRegistry if enable_session_clustering is on.

        Returns None otherwise → zero-behavior-change guarantee (INV-A6-1).
        """
        existing = getattr(self, "_session_cluster_registry", None)
        if existing is not None:
            return existing
        if not bool(getattr(config, "enable_session_clustering", False)):
            self._session_cluster_registry = None
            return None
        from .session_cluster import SessionClusterRegistry
        params = getattr(config, "session_clustering_params", None) or {}
        reg = SessionClusterRegistry(
            k=int(params.get("k", 8)),
            min_jaccard_new_cluster=float(params.get("min_jaccard_new_cluster", 0.1)),
            centroid_max_size=int(params.get("centroid_max_size", 1024)),
            group_top_k=int(params.get("group_top_k", 128)),
        )
        self._session_cluster_registry = reg
        return reg

    def _ensure_hint_weight_state(self):
        """Lazily create the _hint_weight dict + lock + counter.

        Used by A5 _UnifiedScorePolicy. Allocated on first use so that when
        the policy is off it imposes no overhead.
        """
        if getattr(self, "_hint_weight", None) is None:
            self._hint_weight: Dict[int, float] = {}
            self._hint_weight_lock = threading.Lock()
            self._hint_weight_query_count = 0

    def _refresh_cluster_stats(self, force: bool = False) -> None:
        """Refresh cached IVF cluster stats from the backend if available."""
        if not hasattr(self, "index") or not hasattr(self.index, "nlist"):
            self._cluster_stats_last_snapshot = {}
            return
        if not hasattr(faiss, "get_list_activation_stats"):
            self._cluster_stats_last_snapshot = {}
            return

        interval_ms = int(
            getattr(self.config, "cluster_stats_refresh_interval_ms", 100) or 0
        )
        now_ms = time.monotonic() * 1000.0
        if (
            not force
            and interval_ms > 0
            and self._cluster_stats_last_update_ts > 0.0
            and now_ms - self._cluster_stats_last_update_ts < interval_ms
        ):
            return

        try:
            raw_stats = faiss.get_list_activation_stats(self.index)
        except Exception:
            # Be defensive: if backend stats are unavailable, clear snapshot
            self._cluster_stats_last_snapshot = {}
            self._cluster_stats_last_update_ts = now_ms
            return

        parsed: Dict[int, Dict[str, int]] = {}
        for entry in raw_stats or []:
            try:
                lid = int(entry.get("list_id"))  # type: ignore[call-arg]
            except Exception:
                continue
            parsed[lid] = {
                "probe_count": int(entry.get("probe_count", 0)),
                "load_count": int(entry.get("load_count", 0)),
                "last_probe_ts": int(entry.get("last_probe_ts", 0)),
            }

        self._cluster_stats_last_snapshot = parsed
        self._cluster_stats_last_update_ts = now_ms

    def get_cluster_stats(self) -> Dict[int, Dict[str, int]]:
        """Return the latest view of IVF cluster stats (backend-provided)."""
        self._refresh_cluster_stats(force=False)
        # Return a shallow copy to avoid accidental external mutation.
        return dict(self._cluster_stats_last_snapshot)

    @staticmethod
    def _normalize_swap_profile_payload(list_ids: Any, result: Any) -> Tuple[List[int], int, List[int]]:
        try:
            if np.isscalar(list_ids):
                ids = [int(list_ids)]
            else:
                ids = [int(x) for x in np.asarray(list_ids).ravel().tolist()]
        except Exception:
            ids = []
        try:
            if result is None:
                per_list = [0 for _ in ids]
            elif np.isscalar(result):
                per_list = [int(result)]
            else:
                per_list = [int(x) for x in np.asarray(result).ravel().tolist()]
        except Exception:
            per_list = []
        total = int(sum(per_list)) if per_list else 0
        return ids, total, per_list

    def _on_profile_swap_event(
        self,
        op: str,
        list_ids: Any,
        result: Any,
        caller: str = "",
    ) -> None:
        logger_obj = getattr(self, "_schedule_profile_logger", None)
        if logger_obj is None:
            return
        ids, total_bytes, per_list_bytes = self._normalize_swap_profile_payload(
            list_ids, result
        )
        logger_obj.record({
            "event": "ivf_list_load" if op == "load" else "ivf_list_evict",
            "op": str(op),
            "caller": str(caller or ""),
            "list_ids": ids,
            "n_lists": len(ids),
            "attempted_lists": len(ids),
            "success_lists": sum(1 for v in per_list_bytes if int(v) > 0),
            "zero_byte_count": sum(1 for v in per_list_bytes if int(v) <= 0),
            "zero_byte_lists": [
                int(lid)
                for lid, value in zip(ids, per_list_bytes)
                if int(value) <= 0
            ],
            "total_bytes": int(total_bytes),
            "per_list_bytes": per_list_bytes,
        })

    def _mark_residency_source(self, list_ids: List[int], source: str) -> None:
        if not list_ids:
            return
        normalized = str(source or "unknown")
        with self._gpu_list_source_lock:
            for lid in list_ids:
                self._gpu_list_source[int(lid)] = normalized

    def _clear_residency_source(self, list_ids: List[int]) -> None:
        if not list_ids:
            return
        with self._gpu_list_source_lock:
            for lid in list_ids:
                self._gpu_list_source.pop(int(lid), None)

    def _sync_residency_sources_from_index(self, default_source: str) -> None:
        if not getattr(self, "_gpu_eviction_supported", False):
            return
        index = getattr(self, "index", None)
        if index is None or not hasattr(index, "nlist") or not hasattr(faiss, "get_evicted_lists"):
            return
        try:
            nlist = int(getattr(index, "nlist", 0) or 0)
            evicted = {int(x) for x in faiss.get_evicted_lists(index)}
            resident = [lid for lid in range(nlist) if lid not in evicted]
        except Exception:
            return
        with self._gpu_list_source_lock:
            self._gpu_list_source.clear()
            for lid in resident:
                self._gpu_list_source[int(lid)] = str(default_source or "unknown")

    def _gpu_probe_sources(
        self,
        probed: List[int],
        resident: Optional[FrozenSet[int]],
    ) -> Tuple[Dict[str, int], Dict[str, float]]:
        counts: Dict[str, int] = {}
        if not probed or resident is None:
            return counts, {}
        with self._gpu_list_source_lock:
            for lid in probed:
                if int(lid) not in resident:
                    continue
                source = self._gpu_list_source.get(int(lid), "already_resident")
                counts[source] = counts.get(source, 0) + 1
        total = max(1, len(probed))
        fractions = {k: float(v) / float(total) for k, v in counts.items()}
        return counts, fractions

    def _probe_reuse_counts(
        self,
        session_id: Optional[str],
        probed: List[int],
        resident: Optional[FrozenSet[int]],
    ) -> Tuple[int, int, int]:
        if not probed or resident is None:
            return 0, 0, 0
        sid = str(session_id or "")
        gpu_probed = [int(lid) for lid in probed if int(lid) in resident]
        if not gpu_probed:
            return 0, 0, 0
        with self._session_probe_history_lock:
            own_seen = self._session_probe_history.get(sid, set()) if sid else set()
            intra = 0
            inter = 0
            cold = 0
            for lid in gpu_probed:
                if sid and lid in own_seen:
                    intra += 1
                    continue
                seen_sessions = self._list_seen_sessions.get(lid, set())
                if sid:
                    seen_other = any(other != sid for other in seen_sessions)
                else:
                    seen_other = bool(seen_sessions)
                if seen_other:
                    inter += 1
                else:
                    cold += 1
        return intra, inter, cold

    def _record_probe_history(
        self,
        session_id: Optional[str],
        probed: List[int],
    ) -> None:
        if not probed:
            return
        sid = str(session_id or "")
        if not sid:
            return
        with self._session_probe_history_lock:
            bucket = self._session_probe_history[sid]
            for lid in probed:
                ilid = int(lid)
                bucket.add(ilid)
                self._list_seen_sessions[ilid].add(sid)

    # NOTE: IVF placement strategy initialization.
    # Uses gpu_ivf_placement_strategy to determine which IVF lists to preload.
    # For multi-GPU: applies per-shard placement, loading owned lists until each shard's pool is full.
    def _initialize_gpu_ivf_lists(self, config) -> None:
        # Resolve strategy from gpu_ivf_placement_strategy.
        spec = getattr(config, 'gpu_ivf_placement_strategy', 'none')
        kwargs = dict(getattr(config, 'gpu_ivf_placement_params', None) or {})

        # Pass resources for BFD strategy
        if self._gpu_resources:
            kwargs['resources'] = self._gpu_resources[0]

        try:
            strategy = get_placement_strategy(spec, **kwargs)
        except ValueError as exc:
            raise EngineError(str(exc)) from exc

        if isinstance(strategy, NonePlacementStrategy):
            return

        if not self._gpu_eviction_supported:
            raise EngineError(
                "gpu IVF placement strategy requires a GPU IVF index with eviction support"
            )
        if not hasattr(self.index, 'nlist'):
            raise EngineError("gpu IVF placement strategy requires an IVF index with nlist")

        def _candidate_ids_for(idx, allowed_ids: Optional[Iterable[int]] = None) -> List[int]:
            try:
                nlist = int(getattr(idx, "nlist", getattr(self.index, "nlist", 0)) or 0)
            except Exception:
                nlist = int(getattr(self.index, "nlist", 0) or 0)
            allowed = None if allowed_ids is None else {int(x) for x in allowed_ids}
            raw = strategy.get_candidate_ids(idx, config)
            out: List[int] = []
            seen = set()
            for lid in raw:
                try:
                    ilid = int(lid)
                except Exception:
                    continue
                if ilid in seen or ilid < 0:
                    continue
                if nlist > 0 and ilid >= nlist:
                    continue
                if allowed is not None and ilid not in allowed:
                    continue
                seen.add(ilid)
                out.append(ilid)
            return out

        def _sized_by_candidates(idx, candidates: List[int], fallback_ids: Iterable[int]) -> List[Tuple[int, int]]:
            try:
                sizes = faiss.get_list_data_sizes(idx)
            except Exception:
                sizes = []
            ordered_ids = list(candidates) if candidates else list(fallback_ids)
            out: List[Tuple[int, int]] = []
            if len(sizes) > 0:
                for lid in ordered_ids:
                    if 0 <= int(lid) < len(sizes) and int(sizes[int(lid)]) > 0:
                        out.append((int(lid), int(sizes[int(lid)])))
            else:
                out = [(int(lid), 1) for lid in ordered_ids]
            return out

        def _gpu_bytes_by_id(idx, sized_lists: List[Tuple[int, int]]) -> Dict[str, int]:
            return {
                str(int(lid)): int(self._estimate_ivf_list_gpu_bytes(idx, int(cpu_size)))
                for lid, cpu_size in sized_lists
            }

        def _pool_stats(res, dev: int) -> Dict[str, int]:
            if res is None or not hasattr(res, "getPreallocPoolStatsForDevice"):
                return {}
            try:
                stats = res.getPreallocPoolStatsForDevice(int(dev))
                total = int(getattr(stats, "totalBytes", 0) or 0)
                free = int(getattr(stats, "freeBytes", 0) or 0)
                return {
                    "pool_total_bytes": total,
                    "pool_free_bytes": free,
                    "pool_used_bytes": max(0, total - free),
                }
            except Exception:
                return {}

        def _resident_counts(idx) -> Dict[str, int]:
            try:
                nlist = int(getattr(idx, "nlist", getattr(self.index, "nlist", 0)) or 0)
                if nlist <= 0 or not hasattr(faiss, "get_evicted_lists"):
                    return {}
                evicted = {int(x) for x in faiss.get_evicted_lists(idx)}
                return {
                    "resident_lists_after": max(0, nlist - len(evicted)),
                    "evicted_lists_after": len(evicted),
                }
            except Exception:
                return {}

        def _profile_meta() -> Dict[str, Any]:
            profile = getattr(strategy, "profile", None)
            if not isinstance(profile, dict):
                return {}
            out: Dict[str, Any] = {}
            for key in (
                "name",
                "nlist",
                "nprobe",
                "total_requests",
                "total_probes",
                "unique_lists",
                "profile_oracle_capacity_lists",
                "profile_oracle_fraction",
            ):
                if key in profile:
                    out_key = key if key.startswith("profile_") else f"profile_{key}"
                    out[out_key] = profile.get(key)
            return out

        # Check if multi-GPU (has shards)
        shards = list(self._iter_gpu_ivf_shards())
        is_multi_gpu = len(shards) > 0 and self._list_ids_per_shard

        if not is_multi_gpu:
            # Single-GPU: use chunk-aware placement strategy
            logger.debug("_initialize_gpu_ivf_lists: single-GPU, using chunk-aware placement")

            nlist = int(getattr(self.index, 'nlist', 0))
            candidate_ids = _candidate_ids_for(self.index)
            sized_lists = _sized_by_candidates(self.index, candidate_ids, range(nlist))

            if sized_lists:
                # Get GPU resources
                res = self._gpu_resources[0] if self._gpu_resources else None
                dev = self._gpu_device_ids[0] if self._gpu_device_ids else 0

                # Use chunk-aware loading
                total_candidates = len(sized_lists)
                preserve_candidate_order = isinstance(strategy, ProfileBFDPlacementStrategy)
                load_stats = self._chunk_aware_load(
                    self.index,
                    sized_lists,
                    res,
                    dev,
                    preserve_candidate_order=preserve_candidate_order,
                )
                loaded = int(load_stats.get("loaded_lists", 0) or 0)
                skipped = total_candidates - loaded
                logger.debug(
                    "_initialize_gpu_ivf_lists: single-GPU loaded %d/%d strategy candidates (%d skipped), strategy=%s",
                    loaded, total_candidates, skipped, type(strategy).__name__,
                )
                event = {
                    "event": "initial_placement",
                    "strategy": str(spec),
                    "strategy_class": type(strategy).__name__,
                    "device": int(dev),
                    "candidate_lists": int(total_candidates),
                    "candidate_list_ids": [int(lid) for lid, _ in sized_lists],
                    "candidate_list_gpu_bytes_by_id": _gpu_bytes_by_id(self.index, sized_lists),
                    "loaded_lists": int(loaded),
                    "skipped_lists": int(skipped),
                    "profile_path": str(
                        kwargs.get("profile_path")
                        or getattr(strategy, "profile_path", "")
                    ),
                    "candidate_pool_size": int(kwargs.get("candidate_pool_size", 0) or 0),
                    **load_stats,
                    **_pool_stats(res, dev),
                    **_resident_counts(self.index),
                    **_profile_meta(),
                }
                self._record_schedule_profile_event(event)
            return

        # Multi-GPU: per-shard placement
        logger.debug(f"_initialize_gpu_ivf_lists: multi-GPU, {len(shards)} shards, applying per-shard placement")

        for shard_id, shard in enumerate(shards):
            owned_ids = self._list_ids_per_shard[shard_id] if shard_id < len(self._list_ids_per_shard) else []
            if not owned_ids:
                logger.debug(f"_initialize_gpu_ivf_lists: shard {shard_id} - no owned lists")
                continue

            logger.debug(f"_initialize_gpu_ivf_lists: shard {shard_id} - {len(owned_ids)} owned lists")

            candidate_ids = _candidate_ids_for(self.index, allowed_ids=owned_ids)
            sized_lists = _sized_by_candidates(shard, candidate_ids, owned_ids)

            if not sized_lists:
                continue

            # Get GPU resources for this shard
            res = self._gpu_resources[shard_id] if shard_id < len(self._gpu_resources) else None
            dev = self._gpu_device_ids[shard_id] if shard_id < len(self._gpu_device_ids) else 0

            # Use chunk-aware loading
            total_candidates = len(sized_lists)
            preserve_candidate_order = isinstance(strategy, ProfileBFDPlacementStrategy)
            load_stats = self._chunk_aware_load(
                shard,
                sized_lists,
                res,
                dev,
                preserve_candidate_order=preserve_candidate_order,
            )
            loaded = int(load_stats.get("loaded_lists", 0) or 0)
            skipped = total_candidates - loaded
            logger.debug(
                "_initialize_gpu_ivf_lists: shard %d loaded %d/%d lists (%d skipped)",
                shard_id, loaded, total_candidates, skipped,
            )
            event = {
                "event": "initial_placement",
                "strategy": str(spec),
                "strategy_class": type(strategy).__name__,
                "device": int(dev),
                "shard_id": int(shard_id),
                "candidate_lists": int(total_candidates),
                "candidate_list_ids": [int(lid) for lid, _ in sized_lists],
                "candidate_list_gpu_bytes_by_id": _gpu_bytes_by_id(shard, sized_lists),
                "loaded_lists": int(loaded),
                "skipped_lists": int(skipped),
                "profile_path": str(
                    kwargs.get("profile_path")
                    or getattr(strategy, "profile_path", "")
                ),
                "candidate_pool_size": int(kwargs.get("candidate_pool_size", 0) or 0),
                **load_stats,
                **_pool_stats(res, dev),
                **_resident_counts(shard),
                **_profile_meta(),
            }
            self._record_schedule_profile_event(event)

    def _estimate_ivf_list_gpu_bytes(self, index, cpu_size: int) -> int:
        dim = int(getattr(index, "d", 0) or 0)
        cpu_size = int(cpu_size or 0)
        if dim <= 0 or cpu_size <= 0:
            return max(0, cpu_size)
        per_vec = dim * 4 + 8
        num_vecs = cpu_size // per_vec
        if num_vecs <= 0:
            return max(0, cpu_size)
        warp_aligned = ((num_vecs + 31) // 32) * 32
        return int(warp_aligned * dim * 4 + num_vecs * 8)

    def _chunk_aware_load(
        self,
        index,
        sized_lists: List[Tuple[int, int]],
        res,
        dev: int,
        *,
        preserve_candidate_order: bool = False,
    ) -> Dict[str, Any]:
        """Chunk-aware IVF list loading with Best Fit strategy.

        Maximizes GPU memory utilization by trying all chunks and smaller lists.
        Works for both single-GPU and multi-GPU shards.

        Pre-scans sized_lists and skips any list whose estimated GPU interleaved
        size exceeds the pool chunk size (queried from C++ via
        _get_pool_chunk_size()), since no single chunk can hold it.
        Skipped lists are logged at DEBUG level.

        In the BFD loop, uses ``max_contiguous_free_bytes`` (the largest
        single contiguous free block in each chunk) instead of total
        ``free_bytes``, because PreallocMemoryPool::allocateLocked() allocates
        within a single free block and does not span fragment boundaries.

        Args:
            index: GPU index (GpuIndexIVFFlat or shard)
            sized_lists: List of (list_id, size_in_bytes) tuples. For
                profile_bfd this order is the hot-profile priority; for
                largest/BFD this order may be size-based.
            res: StandardGpuResources for the GPU
            dev: GPU device ID

        Returns:
            Startup placement accounting used by the scheduler profile.
        """
        stats: Dict[str, Any] = {
            "loaded_lists": 0,
            "loaded_bytes": 0,
            "loaded_list_ids": [],
            "loaded_list_bytes_by_id": {},
            "loadable_candidate_lists": 0,
            "oversized_candidate_lists": 0,
            "pinned_lists": 0,
            "pinned_bytes": 0,
            "pinned_list_ids": [],
            "unpinned_oversized_lists": 0,
            "unpinned_oversized_bytes": 0,
            "unpinned_oversized_list_ids": [],
            "load_order_policy": (
                "candidate_order_best_fit"
                if preserve_candidate_order
                else "size_desc_best_fit"
            ),
        }

        # NOTE: Estimate GPU interleaved size for each list.
        # This is what allocateLocked() actually needs — it does best-fit
        # across freeBlocks, so a list can only be placed if its GPU size
        # fits in some contiguous free block within a chunk.
        max_chunk = self._get_pool_chunk_size()
        loadable = []  # (lid, gpu_est) — sorted by gpu_est descending below
        oversized = []

        # FIX: Classify oversized lists by scanning ALL of this shard's owned
        # lists (via faiss.get_list_data_sizes), not just the placement-strategy
        # candidate subset in `sized_lists`. Otherwise lists whose gpu_est
        # exceeds the chunk size but which were dropped by the candidate filter
        # (e.g. ProfileBFD's hot-only ranking, or LargestPlacement's BFD break)
        # never reach the pin path and stay off-GPU. Loadable placement still
        # honors the candidate order in `sized_lists` (no regression).
        try:
            _all_owned_sizes = faiss.get_list_data_sizes(index)
        except Exception:
            _all_owned_sizes = []
        oversized_seen: set = set()
        if len(_all_owned_sizes) > 0:
            for _lid_int, _sz_int in enumerate(_all_owned_sizes):
                _sz_int = int(_sz_int)
                if _sz_int <= 0:
                    continue
                _gpu_est = self._estimate_ivf_list_gpu_bytes(index, _sz_int)
                if _gpu_est > max_chunk:
                    oversized.append((int(_lid_int), _sz_int, int(_gpu_est)))
                    oversized_seen.add(int(_lid_int))

        for lid, cpu_size in sized_lists:
            if int(lid) in oversized_seen:
                # Already captured via owned-list scan; don't double-count
                # into loadable (it can't fit in any chunk anyway).
                continue
            gpu_est = self._estimate_ivf_list_gpu_bytes(index, int(cpu_size))
            if gpu_est > max_chunk:
                # Defensive: only reachable if get_list_data_sizes failed
                # above (oversized_seen empty). Preserves pre-fix behavior.
                oversized.append((lid, cpu_size, gpu_est))
                oversized_seen.add(int(lid))
            else:
                loadable.append((lid, gpu_est))
        stats["loadable_candidate_lists"] = int(len(loadable))
        stats["oversized_candidate_lists"] = int(len(oversized))

        if not preserve_candidate_order:
            # Re-sort loadable by GPU-estimated size descending for the
            # traditional largest/BFD placement. Profile-based placement has
            # already encoded value order in sized_lists, so re-sorting here
            # would turn "hot-aware" into "large-aware within the hot pool".
            loadable.sort(key=lambda x: x[1], reverse=True)

        if oversized:
            # NOTE: PIN T-5 — try to pin oversized lists to GPU via
            # the bypass-pool cudaMalloc path (AllocType::PinnedIVFOversized).
            # This replaces the old "log DEBUG and skip" behavior (DEL-P1).
            #
            # Fallback (INV-PIN-7): per-list OOM does NOT abort startup; the
            # list is instead reported as "unpinned" and falls through to the
            # configured gpu_miss_policy (error/auto_fetch/cpu_offload) at
            # runtime — preserving the pre-PIN behavior for that list.
            #
            # Order: size descending so the largest (most cudaMalloc-contended)
            # allocations try first; smaller lists that fit after a failure
            # still get their chance.
            #
            # Toggle (INV-PIN-8): `_pin_oversized_enabled` defaults True;
            # T-7 wires `FaissEnginConfig.pin_oversized_ivf_lists`. When
            # False or C++ lacks `pinOversizedList` (pre-T-3 build), fall
            # back to the legacy skip behavior (preserving zero-regression).
            pin_enabled = getattr(self, "_pin_oversized_enabled", True)
            pin_api = getattr(index, "pinOversizedList", None)
            oversized_sorted = sorted(oversized, key=lambda t: t[2], reverse=True)

            pinned_ids: List[int] = []
            pinned_bytes = 0
            unpinned: List[Tuple[int, int, int]] = []

            if pin_enabled and callable(pin_api):
                for lid, cpu_sz, gpu_sz in oversized_sorted:
                    try:
                        bytes_loaded = int(pin_api(int(lid)))
                        # `pinOversizedList` is idempotent (returns 0 if
                        # already pinned); count both as success.
                        pinned_ids.append(int(lid))
                        pinned_bytes += int(gpu_sz)  # use gpu_est so cache
                                                      # stays consistent with
                                                      # MUB Layer 2 footprint
                                                      # (T-6); bytes_loaded
                                                      # may vary by impl.
                        logger.info(
                            "[PIN] GPU %d: pinned IVF list %d (gpu_est=%.1f MiB, "
                            "returned=%d bytes)",
                            dev, lid, gpu_sz / (1024 ** 2), bytes_loaded,
                        )
                    except Exception as exc:
                        unpinned.append((lid, cpu_sz, gpu_sz))
                        logger.warning(
                            "[PIN] GPU %d: failed to pin IVF list %d "
                            "(gpu_est=%.1f MiB): %s; falling back to "
                            "gpu_miss_policy",
                            dev, lid, gpu_sz / (1024 ** 2), exc,
                        )
            else:
                # Pin disabled or API absent → preserve legacy skip behavior.
                unpinned = list(oversized_sorted)
                reason = (
                    "pin_oversized_ivf_lists=False"
                    if not pin_enabled
                    else "pinOversizedList API not available (pre-T-3 build)"
                )
                logger.debug(
                    "[PIN] GPU %d: skipping %d oversized lists (%s)",
                    dev, len(unpinned), reason,
                )

            # Update per-device cache (INV-PIN-10: ownership follows dev, not
            # re-balanced; the single-GPU / multi-GPU caller supplies dev).
            unpinned_bytes = sum(gpu_sz for _, _, gpu_sz in unpinned)
            self._pinned_oversized_per_device[int(dev)] = {
                "pinned_ids": pinned_ids,
                "pinned_bytes": int(pinned_bytes),
                "unpinned_ids": [int(lid) for lid, _, _ in unpinned],
                "unpinned_bytes": int(unpinned_bytes),
            }
            stats.update({
                "pinned_lists": int(len(pinned_ids)),
                "pinned_bytes": int(pinned_bytes),
                "pinned_list_ids": [int(lid) for lid in pinned_ids],
                "unpinned_oversized_lists": int(len(unpinned)),
                "unpinned_oversized_bytes": int(unpinned_bytes),
                "unpinned_oversized_list_ids": [int(lid) for lid, _, _ in unpinned],
            })

            # Summary log (INFO for pinned, WARNING if any unpinned remain,
            # replaces the old DEBUG per-list skip list — DEL-P1).
            if pinned_ids:
                logger.info(
                    "[PIN] GPU %d: pinned %d oversized lists totaling "
                    "%.2f GB on GPU",
                    dev, len(pinned_ids), pinned_bytes / (1024 ** 3),
                )
            if unpinned:
                logger.warning(
                    "[PIN] GPU %d: %d oversized lists unpinned "
                    "(%.2f GB); will use gpu_miss_policy: %s",
                    dev, len(unpinned), unpinned_bytes / (1024 ** 3),
                    ", ".join(
                        f"list={lid} gpu_est={gpu_sz / (1024**2):.1f}MiB"
                        for lid, _, gpu_sz in unpinned
                    ),
                )

        remaining_lists = loadable.copy()

        while remaining_lists:
            # NOTE: Use max_contiguous_free_bytes, not total
            # free_bytes. allocateLocked() finds the smallest freeBlock that
            # fits the request — it cannot span two adjacent free blocks.
            # Using total free_bytes would over-estimate capacity and cause
            # loadCentroidToGpu to fail with pool-exhausted errors despite
            # the chunk having lots of total free space but only small
            # contiguous holes.
            max_contiguous_free = 0
            if res and hasattr(faiss, 'get_chunk_info'):
                try:
                    chunk_info = faiss.get_chunk_info(res, dev)
                    if chunk_info:
                        max_contiguous_free = max(
                            ci.get('max_contiguous_free_bytes', ci['free_bytes'])
                            for ci in chunk_info
                        )
                except Exception:
                    pass

            # Find the best (largest remaining) list that can fit in any chunk
            best_idx = None
            if max_contiguous_free > 0:
                for i, (lid, gpu_est) in enumerate(remaining_lists):
                    if gpu_est <= max_contiguous_free:
                        best_idx = i
                        break
            else:
                # No chunk info: try loading the largest remaining list
                best_idx = 0

            if best_idx is None:
                # No list can fit any chunk; stop
                break

            lid, gpu_est = remaining_lists.pop(best_idx)
            try:
                bytes_loaded = faiss.load_ivf_lists(index, int(lid))
                if bytes_loaded > 0:
                    stats["loaded_lists"] = int(stats["loaded_lists"]) + 1
                    stats["loaded_bytes"] = int(stats["loaded_bytes"]) + int(bytes_loaded)
                    stats["loaded_list_ids"].append(int(lid))
                    stats["loaded_list_bytes_by_id"][str(int(lid))] = int(bytes_loaded)
                else:
                    # Load returned 0 bytes; skip this list
                    pass
            except Exception:
                # List failed to load (pool full or other issue)
                # Don't retry this list, continue with smaller lists
                pass

        return stats

    def _print_initialization_stats(self) -> None:
        """Print consolidated GPU memory and IVF list statistics."""
        logger.debug(f"_print_initialization_stats: entry, _gpu_eviction_supported={self._gpu_eviction_supported}")

        if not self._gpu_eviction_supported:
            logger.debug("_print_initialization_stats: EARLY RETURN - eviction not supported")
            return

        # Get GPU shards for multi-GPU case
        shards = list(self._iter_gpu_ivf_shards())
        is_multi_gpu = len(shards) > 0
        logger.debug(f"_print_initialization_stats: shards count = {len(shards)}, is_multi_gpu = {is_multi_gpu}")

        # Pool stats (per-device)
        logger.debug(f"_print_initialization_stats: _gpu_resources = {len(self._gpu_resources) if self._gpu_resources else None}, _gpu_device_ids = {self._gpu_device_ids}")
        if self._gpu_resources and self._gpu_device_ids:
            for i, (res, dev) in enumerate(zip(self._gpu_resources, self._gpu_device_ids)):
                logger.debug(f"_print_initialization_stats: GPU {dev}, has getPreallocPoolStatsForDevice = {hasattr(res, 'getPreallocPoolStatsForDevice')}")
                if not hasattr(res, 'getPreallocPoolStatsForDevice'):
                    continue
                try:
                    s = res.getPreallocPoolStatsForDevice(dev)
                    if s.totalBytes <= 0:
                        continue

                    # PIN T-10 (INV-PIN-15): pull per-device pinned accounting.
                    # Prefer C++ `getPinnedOversizedBytes` (authoritative post-
                    # dealloc, T-2); fall back to Python cache populated by
                    # T-5 when the C++ API isn't exposed by the current build.
                    pin_entry = (
                        getattr(self, "_pinned_oversized_per_device", None) or {}
                    ).get(int(dev), {})
                    pinned_count = len(pin_entry.get("pinned_ids", []))
                    if hasattr(res, "getPinnedOversizedBytes"):
                        try:
                            pinned_bytes = int(res.getPinnedOversizedBytes(int(dev)))
                        except Exception:
                            pinned_bytes = int(pin_entry.get("pinned_bytes", 0))
                    else:
                        pinned_bytes = int(pin_entry.get("pinned_bytes", 0))
                    pinned_gb = pinned_bytes / (1024 ** 3)

                    pool_gb = s.totalBytes / (1024**3)
                    reserved_gb = s.reservedBytes / (1024**3)
                    # elastic_budget is pool-only. Fixed overhead includes
                    # temp memory, persistent non-IVF metadata, and pinned data.
                    # utilization = (pool_used + fixed) / (elastic + fixed) * 100
                    elastic_budget = s.totalBytes
                    fixed_device_bytes = int(
                        getattr(s, "fixedDeviceBytes", 0)
                    )
                    fixed = (
                        s.reservedBytes + fixed_device_bytes + pinned_bytes
                    )
                    budget_gb = (elastic_budget + fixed) / (1024 ** 3)
                    chunk_mib = s.chunkSizeBytes / (1024**2)
                    pool_used = s.totalBytes - s.freeBytes
                    used_bytes_total = pool_used + fixed
                    used_gb = used_bytes_total / (1024 ** 3)
                    util_denom = elastic_budget + fixed
                    util = (
                        (used_bytes_total / util_denom * 100)
                        if util_denom > 0 else 0.0
                    )

                    # For multi-GPU, show shard-specific IVF stats if available
                    shard_info = ""
                    if shards and i < len(shards):
                        shard = shards[i]
                        if hasattr(faiss, 'get_evicted_lists'):
                            try:
                                # Use owned count from partition info, not shard.nlist
                                # Each shard has nlist=total_nlist but only owns a subset
                                owned_count = (
                                    len(self._list_ids_per_shard[i])
                                    if i < len(self._list_ids_per_shard)
                                    else int(getattr(shard, 'nlist', 0))
                                )
                                shard_evicted = list(int(x) for x in faiss.get_evicted_lists(shard))
                                # Only count evicted lists that this shard owns
                                owned_evicted = len([lid for lid in shard_evicted if lid in set(self._list_ids_per_shard[i])]) if i < len(self._list_ids_per_shard) else len(shard_evicted)
                                shard_on_gpu = owned_count - owned_evicted
                                # PIN T-10 (INV-PIN-15): pinned list ids are
                                # always on GPU (T-3 isListOnGpu → true), so
                                # get_evicted_lists doesn't include them. But
                                # ensure clarity by annotating the count.
                                shard_info = (
                                    f" | lists: {shard_on_gpu}/{owned_count} on GPU, "
                                    f"{pinned_count} pinned in GPU ({pinned_gb:.2f} GB)"
                                )
                            except Exception:
                                pass
                    elif pinned_count > 0:
                        # Single-GPU path: show pinned stats inline too
                        # (keeps INV-PIN-15 satisfied for 1-GPU setups).
                        nlist_total = int(getattr(self.index, "nlist", 0) or 0)
                        if hasattr(faiss, "get_evicted_lists") and nlist_total > 0:
                            try:
                                evicted = list(
                                    int(x) for x in faiss.get_evicted_lists(self.index)
                                )
                                on_gpu = nlist_total - len(evicted)
                                shard_info = (
                                    f" | lists: {on_gpu}/{nlist_total} on GPU, "
                                    f"{pinned_count} pinned in GPU ({pinned_gb:.2f} GB)"
                                )
                            except Exception:
                                pass

                    logger.info(
                        f"[GPU {dev}] Pool initialized: "
                        f"{s.chunkCount} chunks "
                        f"(pool={pool_gb:.2f} GB, "
                        f"reserved={reserved_gb:.2f} GB, "
                        f"pinned={pinned_gb:.2f} GB, "
                        f"budget={budget_gb:.2f} GB, "
                        f"chunkSize={chunk_mib:.0f} MiB) "
                        f"| utilization: {used_gb:.2f} GB ({util:.1f}%)"
                        f"{shard_info}"
                    )
                except Exception as e:
                    logger.warning(f"Failed to print pool stats for GPU {dev}: {e}")

        # Overall IVF list statistics (from main index or aggregate shards)
        try:
            # Try to get overall stats from shards or main index
            total_nlist = 0
            total_on_gpu = 0
            total_off_gpu = 0
            total_off_gpu_size = 0

            if shards and self._list_ids_per_shard:
                # Multi-GPU: use partition info for correct counting
                # Each shard has nlist=total_nlist but only owns a subset
                for shard_id, shard in enumerate(shards):
                    if not hasattr(faiss, 'get_evicted_lists'):
                        continue

                    owned_ids = self._list_ids_per_shard[shard_id] if shard_id < len(self._list_ids_per_shard) else []
                    if not owned_ids:
                        continue

                    owned_set = set(owned_ids)
                    total_nlist += len(owned_ids)

                    shard_evicted = list(int(x) for x in faiss.get_evicted_lists(shard))
                    # Only count evicted lists that this shard owns
                    owned_evicted = [lid for lid in shard_evicted if lid in owned_set]
                    total_on_gpu += len(owned_ids) - len(owned_evicted)
                    total_off_gpu += len(owned_evicted)

                    # Calculate off-GPU data size for this shard's owned evicted lists
                    if hasattr(faiss, 'get_list_data_sizes'):
                        sizes = faiss.get_list_data_sizes(shard)
                        for lid in owned_evicted:
                            if 0 <= lid < len(sizes):
                                total_off_gpu_size += int(sizes[lid])
            else:
                # Single GPU: use main index
                if hasattr(self.index, 'nlist') and hasattr(faiss, 'get_evicted_lists'):
                    total_nlist = int(self.index.nlist)
                    evicted_list = list(int(x) for x in faiss.get_evicted_lists(self.index))
                    total_on_gpu = total_nlist - len(evicted_list)
                    total_off_gpu = len(evicted_list)

                    if hasattr(faiss, 'get_list_data_sizes'):
                        sizes = faiss.get_list_data_sizes(self.index)
                        for lid in evicted_list:
                            if 0 <= lid < len(sizes):
                                total_off_gpu_size += int(sizes[lid])

            if total_nlist > 0:
                off_gpu_gb = total_off_gpu_size / (1024**3)
                logger.info(
                    f"[GPU] IVF lists: {total_on_gpu} / {total_nlist} on GPU, "
                    f"{total_off_gpu} off-GPU ({off_gpu_gb:.2f} GB)"
                )
        except Exception as e:
            logger.warning(f"Failed to print IVF stats: {e}")

    def _evict_one_list(
        self,
        protected: set,
        protect_override: Optional["FrozenSet[int]"] = None,
    ) -> Optional[int]:
        """Select a victim via cluster_policy and evict it.

        INV-PROTECT-2 (T-5): if ``protect_override is not None``, it is
        merged into ``protected`` (so the chosen victim is never a member
        of the snapshotted protect set) WITHOUT the policy re-computing its
        own protect_set on each call.
        INV-INFLIGHT-2 (T-4): if the caller's thread is inside a search
        reader context, the current batch's probe IDs (from ``_TLS``) are
        ALSO merged into ``protected`` so an in-flight list is never chosen.
        """
        # Backend-driven policy using C++ activation stats.
        policy = getattr(self, "_cluster_policy", None)
        if policy is not None:
            self._refresh_cluster_stats(force=False)
            stats = getattr(self, "_cluster_stats_last_snapshot", {}) or {}
            # PIN T-9 C5: merge pinned list IDs into the `protected` set so
            # eviction policies (LRU/LFU/SessionAware) never return a pinned
            # id as victim (INV-PIN-5). Pinned lists live outside the
            # elastic pool and cannot be evicted; even if the policy picks
            # one, the downstream `evictCentroidToCpu` (T-3) would refuse
            # and return 0 — but filtering at the policy layer is cheaper
            # and avoids spurious retries in the chunkAwareEvict callback.
            pinned_ids = self._all_pinned_list_ids()
            protected_ext = set(protected) if not isinstance(protected, set) else set(protected)
            if pinned_ids:
                protected_ext |= pinned_ids
            # T-4 INV-INFLIGHT-2: add current batch's probe IDs.
            inflight = _current_thread_batch_probe_ids()
            if inflight:
                protected_ext |= set(inflight)
            # T-5 INV-PROTECT-2: add snapshotted protect set so the policy
            # does NOT need to recompute its own protect_set this call.
            if protect_override is not None:
                protected_ext |= set(protect_override)
            try:
                victim = policy.select_eviction_candidate(stats, protected_ext)
            except Exception:
                victim = None

            if victim is not None:
                try:
                    if hasattr(faiss, "is_list_on_gpu") and not faiss.is_list_on_gpu(
                        self.index, int(victim)
                    ):
                        victim = None
                    else:
                        faiss.evict_ivf_lists(self.index, int(victim))
                        self._clear_residency_source([int(victim)])
                        return int(victim)
                except Exception as exc:
                    raise EvictionPolicyError(
                        f"failed to evict IVF list {victim}"
                    ) from exc

        return None

    # PIN T-9 helper: union of all pinned list IDs across devices. O(K) where
    # K = total pinned lists (typically ≤ number of oversized lists, very
    # small in practice). Called by cost models (C5/C9/C15/C16) that need to
    # filter pinned out of their candidate pools.
    def _all_pinned_list_ids(self) -> set:
        cache = getattr(self, "_pinned_oversized_per_device", None) or {}
        result: set = set()
        for dev_entry in cache.values():
            for lid in dev_entry.get("pinned_ids", ()):
                result.add(int(lid))
        return result

    def evict_lists(self, list_ids: List[int]) -> Dict[int, int]:
        """Manually evict a collection of IVF lists to CPU.

        Returns a mapping from list_id to reclaimed bytes. Raises
        EvictionPolicyError if eviction is not supported.
        """
        if not self._gpu_eviction_supported:
            raise EvictionPolicyError("GPU eviction is not supported by this index")
        if not list_ids:
            return {}
        self._validate_ivf_list_ids(list_ids, op_name="evict")
        reclaimed: Dict[int, int] = {}
        for lid in list_ids:
            try:
                bytes_freed = faiss.evict_ivf_lists(self.index, int(lid))
                if int(bytes_freed) > 0:
                    reclaimed[int(lid)] = int(bytes_freed)
                    self._clear_residency_source([int(lid)])
            except Exception as exc:
                raise EvictionPolicyError(
                    f"failed to evict IVF list {lid}"
                ) from exc
        stable_swapper = getattr(self, "_stable_swap_worker", None)
        if stable_swapper is not None and reclaimed:
            try:
                stable_swapper.note_evicted(reclaimed)
            except Exception:
                pass
        return reclaimed

    def load_lists(self, list_ids: List[int], *, source: str = "manual_load") -> Dict[int, int]:
        """Manually load a collection of IVF lists back to GPU.

        Returns a mapping from list_id to loaded bytes. Raises
        EvictionPolicyError if loading fails.
        """
        if not self._gpu_eviction_supported:
            raise EvictionPolicyError("GPU eviction/load is not supported by this index")
        if not list_ids:
            return {}
        self._validate_ivf_list_ids(list_ids, op_name="load")
        loaded: Dict[int, int] = {}
        for lid in list_ids:
            try:
                was_on_gpu = False
                if hasattr(faiss, "is_list_on_gpu"):
                    try:
                        was_on_gpu = bool(faiss.is_list_on_gpu(self.index, int(lid)))
                    except Exception:
                        was_on_gpu = False
                bytes_loaded = faiss.load_ivf_lists(self.index, int(lid))
                if int(bytes_loaded) > 0:
                    loaded[int(lid)] = int(bytes_loaded)
                if int(bytes_loaded) > 0 or was_on_gpu:
                    self._mark_residency_source([int(lid)], source)
            except Exception as exc:
                raise EvictionPolicyError(
                    f"failed to load IVF list {lid} to GPU"
                ) from exc
        stable_swapper = getattr(self, "_stable_swap_worker", None)
        if stable_swapper is not None and loaded:
            try:
                stable_swapper.note_loaded(loaded)
            except Exception:
                pass
        return loaded

    # NOTE: (literag) Strict list id validation for swap operations.
    def _validate_ivf_list_ids(self, list_ids: List[int], op_name: str) -> None:
        if not isinstance(list_ids, list):
            raise EvictionPolicyError(f"{op_name} requires list_ids as a list")
        if not all(isinstance(lid, (int, np.integer)) for lid in list_ids):
            raise EvictionPolicyError(f"{op_name} list_ids must contain integers only")
        if hasattr(self.index, "nlist"):
            nlist = int(getattr(self.index, "nlist", 0))
            for lid in list_ids:
                ivf_lid = int(lid)
                if ivf_lid < 0 or ivf_lid >= nlist:
                    raise EvictionPolicyError(
                        f"{op_name} list_id {ivf_lid} out of valid range [0, {nlist - 1}]"
                    )
            return

        if self._list_ids_per_shard:
            valid_ids = {int(lid) for ids in self._list_ids_per_shard for lid in ids}
            for lid in list_ids:
                ivf_lid = int(lid)
                if ivf_lid not in valid_ids:
                    raise EvictionPolicyError(
                        f"{op_name} list_id {ivf_lid} is not owned by any configured shard"
                    )
            return

        raise EvictionPolicyError(f"{op_name} requires an IVF index with list ownership metadata")

    # NOTE: Rebalance IVF lists between GPU and CPU based on access statistics.
    # Can be called manually or scheduled periodically during search idle periods.
    def rebalance(
        self,
        target_fraction: float = 0.8,
        reserve_bytes: int = 0,
        sort_by_frequency: bool = True,
        override_pool_total_bytes: int = 0,
        gpu_id: Optional[int] = None,
    ) -> Optional[List[dict]]:
        """
        Single-GPU IVF data rebalance:
        1. Compact Chunk space to reduce fragmentation
        2. Balance CPU/GPU data heat: hot data stays on GPU, cold data evicted to CPU

        T-O (audit P0-2 fix): keyword arguments are now threaded through to
        ``faiss.rebalance_ivf_lists``, which forwards them to the SWIG
        ``GpuIndexIVFFlat_rebalanceWithOptions`` shim and on to the C++
        ``RebalanceOptions`` struct. Older Faiss builds without the shim
        will emit a RuntimeWarning and fall back to C++ defaults.

        T-P: ``gpu_id`` selects a single shard (by index in
        ``_iter_gpu_ivf_shards()``); ``None`` runs on every shard
        (back-compat). Out-of-range ``gpu_id`` returns ``None`` rather than
        raising so callers can probe optimistically.
        """
        if not self._gpu_eviction_supported:
            return None

        if not hasattr(faiss, "rebalance_ivf_lists"):
            return None

        kwargs = {
            "target_gpu_fill_fraction": float(target_fraction),
            "reserve_bytes": int(reserve_bytes),
            "sort_by_frequency": bool(sort_by_frequency),
            "override_pool_total_bytes": int(override_pool_total_bytes),
        }

        shards = list(self._iter_gpu_ivf_shards())
        if shards:
            # T-P: optionally restrict to one shard.
            if gpu_id is not None:
                if gpu_id < 0 or gpu_id >= len(shards):
                    logger.warning(
                        "rebalance: gpu_id=%d out of range (n_shards=%d); "
                        "returning None",
                        gpu_id, len(shards),
                    )
                    return None
                shards = [shards[gpu_id]]
            try:
                from .. import gpu_wrappers

                # (D) INV-LO-2: hold one writer barrier across the atomic
                # multi-shard effect while the independent GPU migrations run
                # concurrently. Results remain in shard order.
                with self._search_lock.writer():
                    return gpu_wrappers.rebalance_ivf_shards(
                        shards,
                        [kwargs for _ in shards],
                    )
            except Exception:
                logger.exception("parallel IVF rebalance failed")
                return None
        else:
            # Single-shard / non-shard case.  ``gpu_id`` can be None or 0.
            if gpu_id not in (None, 0):
                logger.warning(
                    "rebalance: gpu_id=%d but engine has no shard list",
                    gpu_id,
                )
                return None
            try:
                # (D) INV-LO-2: writer — see above.
                with self._search_lock.writer():
                    return [faiss.rebalance_ivf_lists(self.index, **kwargs)]
            except Exception:
                return None

    # NOTE: T-Q: unified intra+inter chunk compaction.
    #
    # Conceptual model
    # ----------------
    # *Intra* fragmentation = a chunk's free space is split across multiple
    # ``freeBlocks`` (large allocations fail despite high ``freeBytes``).
    # *Inter* fragmentation = many chunks each partially used, no
    # fully-free chunk for shrink to release.  Both stem from the same
    # root cause: live allocations are placed sub-optimally.  Therefore
    # the same primitive — *relocate live allocations to densify some
    # chunks while emptying others* — fixes both simultaneously.
    #
    # Algorithm (drain-then-reload)
    # -----------------------------
    # 1. Snapshot per-chunk usage and resident-list inventory.
    # 2. Pick the K most under-used chunks (``used_ratio`` lowest) as the
    #    "drain pool" — their lists will be relocated.
    # 3. Batch-evict every list in the drain pool to CPU.  The drain
    #    chunks are now fully-free, so the pool's best-fit allocator
    #    cannot place reloaded lists back onto them.
    # 4. Batch-reload those lists.  The allocator's best-fit picks the
    #    densest remaining chunks with enough contiguous free space →
    #    intra-fragmentation drops in the destinations and inter-
    #    fragmentation drops globally (drain chunks become release
    #    candidates on the next shrink).
    #
    # Overhead controls (INV-Compact-1..3)
    # ------------------------------------
    # INV-Compact-1: the operation is bounded by ``max_bytes_moved``
    #   per call so total GPU↔CPU traffic is predictable regardless of
    #   fragmentation level.
    # INV-Compact-2: each evict/reload acquires ``evictionMutex_`` for
    #   the duration of one list move only — concurrent search pays at
    #   most a sub-millisecond stall per move, never a global lock.
    # INV-Compact-3: no new C++ primitives — uses ``evict_ivf_lists`` /
    #   ``load_ivf_lists`` and the existing pool best-fit allocator.
    def compact(
        self,
        gpu_id: Optional[int] = None,
        max_bytes_moved: int = 256 * 1024 * 1024,
        drain_threshold: float = 0.5,
        max_drain_chunks: int = 4,
        skip_if_qps_above: Optional[float] = None,
    ) -> Optional[List[Dict[str, Any]]]:
        """Unified intra+inter chunk compaction via drain-then-reload.

        Args:
            gpu_id: shard index to compact; ``None`` = every shard.
            max_bytes_moved: hard cap on bytes copied per call (across
                all moves combined).  Smaller values amortize the cost
                across more periodic invocations.
            drain_threshold: a chunk is eligible for draining when its
                ``used_bytes / total_bytes`` is at most this fraction.
            max_drain_chunks: cap on the number of source chunks emptied
                per call (per shard).  Limits the lock-contention budget.
            skip_if_qps_above: if the current ServingInfo arrival rate
                (1/s) exceeds this threshold, return without compacting.
                ``None`` disables QPS-based gating.

        Returns:
            None when the engine cannot compact (e.g. eviction unsupported
            or no eligible drain chunk).  Otherwise a list of per-shard
            stats dicts with keys: ``gpu_id``, ``drain_chunks``,
            ``lists_moved``, ``bytes_moved``, ``fully_free_chunks_after``,
            ``skipped_reason``.
        """
        if not self._gpu_eviction_supported:
            return None
        if not (
            hasattr(faiss, "evict_ivf_lists")
            and hasattr(faiss, "load_ivf_lists")
        ):
            return None

        # Optional QPS gate.  Reads ServingInfo SHM via the engine's own
        # accessor when available; failure is non-fatal (treat as low QPS).
        if skip_if_qps_above is not None:
            try:
                qps = self._estimate_current_qps_()
            except Exception:
                qps = 0.0
            if qps > float(skip_if_qps_above):
                qps_skip = [{
                    "gpu_id": gpu_id if gpu_id is not None else -1,
                    "drain_chunks": [],
                    "lists_moved": 0,
                    "bytes_moved": 0,
                    "fully_free_chunks_after": 0,
                    "skipped_reason": f"qps={qps:.1f} > {skip_if_qps_above}",
                }]
                if getattr(self, "_obs_logger", None) is not None:
                    try:
                        self._obs_logger.record_compact(qps_skip)
                    except Exception:
                        pass
                return qps_skip

        from ..gpu_wrappers import (
            get_chunk_info,
            get_resident_list_ptrs,
            evict_ivf_lists,
            load_ivf_lists,
        )

        shards = list(self._iter_gpu_ivf_shards())
        if not shards:
            return None
        resources = getattr(self, "_gpu_resources", None) or []
        devices = getattr(self, "_gpu_device_ids", None) or []
        if gpu_id is not None:
            if gpu_id < 0 or gpu_id >= len(shards):
                logger.warning(
                    "compact: gpu_id=%d out of range (n_shards=%d)",
                    gpu_id, len(shards),
                )
                return None
            shard_indices = [gpu_id]
        else:
            shard_indices = list(range(len(shards)))

        # Distribute the global byte budget across the shards we'll touch
        # so a single GPU can't monopolize the call.
        per_shard_budget = max(
            1,
            int(max_bytes_moved) // max(1, len(shard_indices)),
        )
        results: List[Dict[str, Any]] = []
        for si in shard_indices:
            shard = shards[si]
            res = resources[si] if si < len(resources) else None
            dev = int(devices[si]) if si < len(devices) else 0
            try:
                stats = self._compact_one_shard_(
                    shard=shard,
                    resource=res,
                    device_id=dev,
                    gpu_index=si,
                    max_bytes_moved=per_shard_budget,
                    drain_threshold=float(drain_threshold),
                    max_drain_chunks=int(max_drain_chunks),
                    get_chunk_info=get_chunk_info,
                    get_resident_list_ptrs=get_resident_list_ptrs,
                    evict_ivf_lists=evict_ivf_lists,
                    load_ivf_lists=load_ivf_lists,
                )
                results.append(stats)
            except Exception as exc:
                logger.warning(
                    "compact: shard %d (device %d) failed: %s",
                    si, dev, exc,
                )
                results.append({
                    "gpu_id": si,
                    "drain_chunks": [],
                    "lists_moved": 0,
                    "bytes_moved": 0,
                    "fully_free_chunks_after": 0,
                    "skipped_reason": f"error: {exc}",
                })
        if getattr(self, "_obs_logger", None) is not None:
            try:
                self._obs_logger.record_compact(results)
            except Exception as exc:
                logger.debug("[OBS] record_compact failed: %s", exc)
        return results

    def _compact_one_shard_(
        self,
        shard,
        resource,
        device_id: int,
        gpu_index: int,
        max_bytes_moved: int,
        drain_threshold: float,
        max_drain_chunks: int,
        get_chunk_info,
        get_resident_list_ptrs,
        evict_ivf_lists,
        load_ivf_lists,
    ) -> Dict[str, Any]:
        """Per-shard drain-then-reload helper.  See ``compact()`` for the
        algorithm description.  Held under self._search_lock for the
        snapshot phase only; eviction/reload run outside it so search
        can interleave between list moves.
        """
        # --- Snapshot phase (consistent under _search_lock) -----------
        # (D) INV-LO-1: compact snapshot only READS chunk info + resident list
        # pointers. No structural changes here — reader lock is correct.
        with self._search_lock.reader():
            if resource is not None:
                chunks = get_chunk_info(resource, device_id)
            else:
                chunks = []
            resident = get_resident_list_ptrs(shard) if shard is not None else []

        if not chunks or not resident:
            return {
                "gpu_id": gpu_index,
                "drain_chunks": [],
                "lists_moved": 0,
                "bytes_moved": 0,
                "fully_free_chunks_after": sum(
                    1 for c in chunks if c.get("free_bytes", 0) >= c.get("total_bytes", 0)
                ),
                "skipped_reason": "no chunks or no resident lists",
            }

        # Attribute lists to chunks via base-address range lookup
        # (mirrors T-F's get_pool_layout logic; kept local to avoid
        # cross-module entanglement).
        import bisect
        sorted_chunk_idx = sorted(
            range(len(chunks)), key=lambda k: chunks[k]["base"]
        )
        bases = [chunks[k]["base"] for k in sorted_chunk_idx]
        for c in chunks:
            c.setdefault("list_ids", [])
            c.setdefault("list_bytes", [])
        for entry in resident:
            ptr = int(entry["gpu_ptr"])
            if not bases:
                continue
            pos = bisect.bisect_right(bases, ptr) - 1
            if pos < 0:
                continue
            ck = chunks[sorted_chunk_idx[pos]]
            if ptr >= ck["base"] + ck["total_bytes"]:
                continue
            ck["list_ids"].append(int(entry["list_id"]))
            ck["list_bytes"].append(int(entry["bytes"]))

        # --- Plan phase: pick drain pool ------------------------------
        # used_ratio = (total - free) / total. Fully-free chunks (ratio=0)
        # are excluded since they need no compaction; nothing to evict.
        candidates = []
        for c in chunks:
            tb = max(1, int(c.get("total_bytes", 0)))
            fb = int(c.get("free_bytes", 0))
            used_ratio = max(0.0, (tb - fb)) / tb
            n_lists = len(c.get("list_ids", []))
            resident_bytes = sum(max(0, int(x)) for x in c.get("list_bytes", []))
            if 0.0 < used_ratio <= drain_threshold and n_lists > 0:
                candidates.append((resident_bytes, used_ratio, c))
        # Lowest relocation cost first. used_ratio is only a tie-breaker, so a
        # large mostly-empty chunk no longer displaces a smaller cheap drain.
        candidates.sort(key=lambda kv: (kv[0], kv[1]))
        drain = [c for _, _, c in candidates[:max_drain_chunks]]

        if not drain:
            return {
                "gpu_id": gpu_index,
                "drain_chunks": [],
                "lists_moved": 0,
                "bytes_moved": 0,
                "fully_free_chunks_after": sum(
                    1 for c in chunks if int(c.get("free_bytes", 0)) >= int(c.get("total_bytes", 0))
                ),
                "skipped_reason": "no drain candidates below threshold",
            }

        # Collect lists to relocate, smallest first so the byte budget
        # buys the most moves (each move is one lock acquisition).
        to_relocate: List[Tuple[int, int]] = []  # (lid, bytes)
        for c in drain:
            for lid, by in zip(c["list_ids"], c["list_bytes"]):
                to_relocate.append((int(lid), int(by)))
        to_relocate.sort(key=lambda lb: lb[1])

        bytes_moved = 0
        evicted: List[int] = []
        for lid, by in to_relocate:
            if by <= 0:
                continue
            if bytes_moved + by > max_bytes_moved:
                break
            evicted.append(lid)
            bytes_moved += by

        if not evicted:
            return {
                "gpu_id": gpu_index,
                "drain_chunks": [int(c["chunk_id"]) for c in drain],
                "lists_moved": 0,
                "bytes_moved": 0,
                "fully_free_chunks_after": sum(
                    1 for c in chunks if int(c.get("free_bytes", 0)) >= int(c.get("total_bytes", 0))
                ),
                "skipped_reason": "budget too small for any list",
            }

        # --- Execute phase: batch evict, then batch reload ------------
        # Batching matters for INV correctness: by evicting the entire
        # drain set first, the source chunks become fully-free *before*
        # any reload runs, so the best-fit allocator cannot place a
        # reloaded list back onto a draining chunk.
        try:
            evict_ivf_lists(shard, evicted)
        except Exception as exc:
            logger.warning(
                "compact: evict_ivf_lists failed on shard %d: %s",
                gpu_index, exc,
            )
            return {
                "gpu_id": gpu_index,
                "drain_chunks": [int(c["chunk_id"]) for c in drain],
                "lists_moved": 0,
                "bytes_moved": 0,
                "fully_free_chunks_after": 0,
                "skipped_reason": f"evict failed: {exc}",
            }

        try:
            load_ivf_lists(shard, evicted)
        except Exception as exc:
            logger.warning(
                "compact: load_ivf_lists failed on shard %d after evict; "
                "lists remain on CPU and will be auto-fetched on next "
                "search: %s",
                gpu_index, exc,
            )
            # Don't fail the whole call — eviction already paid off
            # in pool space; auto-fetch (or the next manual rebalance)
            # restores access.
            return {
                "gpu_id": gpu_index,
                "drain_chunks": [int(c["chunk_id"]) for c in drain],
                "lists_moved": 0,
                "bytes_moved": int(bytes_moved),
                "fully_free_chunks_after": 0,
                "skipped_reason": f"reload failed (evict succeeded): {exc}",
            }

        # --- Post-snapshot: count how many chunks ended up fully-free.
        try:
            # (D) INV-LO-1: read-only chunk info — reader lock.
            with self._search_lock.reader():
                post_chunks = (
                    get_chunk_info(resource, device_id)
                    if resource is not None else []
                )
            fully_free_after = sum(
                1 for c in post_chunks
                if int(c.get("free_bytes", 0)) >= int(c.get("total_bytes", 0))
            )
        except Exception:
            fully_free_after = -1

        return {
            "gpu_id": gpu_index,
            "drain_chunks": [int(c["chunk_id"]) for c in drain],
            "lists_moved": int(len(evicted)),
            "bytes_moved": int(bytes_moved),
            "fully_free_chunks_after": int(fully_free_after),
            "skipped_reason": None,
        }

    def _estimate_current_qps_(self) -> float:
        """Best-effort QPS estimate from ServingInfo SHM.

        Reads ``arrival_count`` twice ~50 ms apart and divides by the
        elapsed wall-clock seconds.  Falls back to 0.0 if the engine
        has no ServingInfo channel or the read fails.
        """
        getter = getattr(self, "get_serving_info", None)
        if getter is None:
            return 0.0
        try:
            t0 = time.monotonic()
            s0 = getter()
            time.sleep(0.05)
            t1 = time.monotonic()
            s1 = getter()
        except Exception:
            return 0.0
        a0 = int(getattr(s0, "arrival_count", 0) or 0)
        a1 = int(getattr(s1, "arrival_count", 0) or 0)
        dt = max(1e-3, t1 - t0)
        return max(0.0, (a1 - a0) / dt)

    # NOTE: Removed simulate_onload_cluster: referenced undefined `kv_array`
    # and was dead code. Use gpu_ivf_placement_strategy for controlled preloading instead.

    # NOTE: Persist current per-list activation stats for StatsRestorePlacementStrategy.
    # Call at session end to enable warm-start preloading on the next launch.
    def save_activation_stats(self, path: str) -> None:
        if not hasattr(faiss, 'get_list_activation_stats'):
            raise EngineError("get_list_activation_stats not available")
        stats = faiss.get_list_activation_stats(self.index)
        data = {
            str(s['list_id']): {
                'probe_count': s['probe_count'],
                'last_probe_ts': s['last_probe_ts'],
            }
            for s in (stats or [])
        }
        with open(path, 'w', encoding='utf-8') as f:
            json.dump(data, f)

    def _active_staged_adapter(self):
        """Return the active staged adapter (if any).

        NOTE: Priority: ours > vectorliterag > heterag.
        Only one adapter can be active at a time.
        """
        if self._ours_adapter is not None:
            return self._ours_adapter
        if self._vectorliterag_adapter is not None:
            return self._vectorliterag_adapter
        return self._heterag_adapter

    def _run_staged_batch_search(
        self,
        *,
        query_list: List[str],
        query_id_list: Optional[List[SchedulerRequest]],
        num: int,
        return_score: bool,
    ):
        """Shared batch path for staged plugins."""
        if query_id_list is None:
            query_id_list = []
        results = []
        scores = []
        batch_size = self.batch_size
        for start_idx in range(0, len(query_list), batch_size):
            query_batch = query_list[start_idx: start_idx + batch_size]
            query_id_batch = query_id_list[start_idx: start_idx + batch_size]
            batch_emb = self.encoder.encode(query_batch)
            batch_result = self._batch_search_preencoded(
                embeddings=batch_emb,
                query_id_list=query_id_batch,
                num=num,
                return_score=return_score,
                query_list=query_batch,
            )
            if return_score:
                batch_results, batch_scores = batch_result
                results.extend(batch_results)
                scores.extend(batch_scores)
            else:
                results.extend(batch_result)
        if return_score:
            return results, scores
        return results

    def _dispatch_staged_preencoded(
        self,
        *,
        embeddings: "np.ndarray",
        query_id_list: Optional[List[SchedulerRequest]],
        num: int,
        return_score: bool,
        query_list: Optional[List[str]],
    ):
        """Dispatch to the currently active staged adapter."""
        adapter = self._active_staged_adapter()
        if adapter is None:
            return None
        if query_id_list is None:
            query_id_list = []
        if query_list is None:
            query_list = [getattr(req, "query", "") for req in query_id_list]
        if len(query_list) != len(embeddings):
            query_list = list(query_list) + [""] * (len(embeddings) - len(query_list))
            query_list = query_list[: len(embeddings)]
        return adapter.search_preencoded(
            embeddings=embeddings,
            query_texts=query_list,
            query_id_list=query_id_list,
            num=num,
            return_score=return_score,
        )

    def _search(self, query: str, num: int = None, return_score=False, eval_cache=False):
        if num is None:
            num = self.topk
        if self._active_staged_adapter() is not None:
            query_emb = self.encoder.encode([query])
            result = self._batch_search_preencoded(
                embeddings=query_emb,
                query_id_list=None,
                num=num,
                return_score=return_score,
                query_list=[query],
            )
            if return_score:
                results, scores = result
                return results[0], scores[0]
            return result[0]
        query_emb = self.encoder.encode(query)
        scores, idxs = self.index.search(query_emb, k=num)
        scores = scores.tolist()
        idxs = idxs[0]
        scores = scores[0]

        results = load_docs(self.corpus, idxs)
        if return_score:
            return results, scores
        else:
            return results

    def _batch_search(
        self,
        query_list: List[str],
        query_id_list: Optional[List[SchedulerRequest]] = None,
        num: int = None,
        return_score: bool = False,
        eval_cache: bool = False,
    ):
        if isinstance(query_list, str):
            query_list = [query_list]
        if num is None:
            num = self.topk
        if query_id_list is None:
            query_id_list = []

        batch_size = self.batch_size

        if self._active_staged_adapter() is not None:
            return self._run_staged_batch_search(
                query_list=query_list,
                query_id_list=query_id_list,
                num=num,
                return_score=return_score,
            )

        results = []
        results_emb = None
        scores = []

        encode_time = 0
        search_time = 0
        post_time = 0
        

        for start_idx in range(0, len(query_list), batch_size):

            t1 = time.time()

            query_batch = query_list[start_idx : start_idx + batch_size]
            query_id_batch = query_id_list[start_idx : start_idx + batch_size]

            batch_emb = self.encoder.encode(query_batch)

            t2 = time.time()
            encode_time += t2 - t1

            if self.return_embedding and hasattr(self.index, 'search_with_cluster_id'):
                batch_scores, batch_idxs, cluster_min, _ = self.index.search_with_cluster_id(batch_emb, k=num)
            else:
                batch_scores, batch_idxs = self.index.search(batch_emb, k=num)
                cluster_min = None

            if self.return_embedding:
                profile_search_scores, profile_search_idxs = self.index.search(batch_emb, k=20)
                for profile_search_score in profile_search_scores:
                    self.top1.append(profile_search_score[0])
                    self.top5.append(profile_search_score[4])
                    self.top20.append(profile_search_score[19])

            t3 = time.time()
            search_time += t3 - t2

            batch_scores = batch_scores.tolist()
            batch_idxs = batch_idxs.tolist()

            flat_idxs = sum(batch_idxs, [])
            batch_results = load_docs(self.corpus, flat_idxs)
            batch_results = [batch_results[i * num : (i + 1) * num] for i in range(len(batch_idxs))]

            scores.extend(batch_scores)
            results.extend(batch_results)


            if (self.return_embedding):
                if results_emb is None:
                    results_emb = EmbeddingInfo()
                results_emb.update(query_emb = batch_emb, retrieval_score = batch_scores)

            t4 = time.time()
            post_time += t4 - t3

            centroid_distances, batch_assigned_centroids = self.index.quantizer.search(batch_emb, self.config.nprobe)
            for centroid in batch_assigned_centroids:
                for centroid_id in centroid:
                    if centroid_id not in self.skewness_dict:
                        self.skewness_dict[centroid_id] = 1
                    else:
                        self.skewness_dict[centroid_id] += 1

            if (self.return_embedding):
                if isinstance(self.index, faiss.IndexIVFFlat):

                    centroids = self.index.quantizer.reconstruct_n(0, self.index.nlist)

                    centroid_distances2, batch_assigned_centroids2 = self.index.quantizer.search(batch_emb, self.index.nlist)

                    for taskid, query_str, query_emb, assigned_centroid, batch_data, batch_idx, topk_score, centroid_distance, cluster_min_distance \
                        in zip(query_id_batch, query_list, batch_emb, batch_assigned_centroids, batch_results, batch_idxs, batch_scores, centroid_distances, cluster_min):

                        for centroid in assigned_centroid:
                            self.total_cluster_search_num += 1
                            if centroid in self.onload_cluster:
                                self.onload_cluster_hit += 1

                        last_topk_score = topk_score[-1]

                        # update cluster ranking
                        largest_cluster_ranking = 0
                        for min_cid, min_dist in enumerate(cluster_min_distance):
                            if min_dist <= last_topk_score:
                                largest_cluster_ranking = min_cid
                        self.largest_cluster_ranking.append(largest_cluster_ranking)

                        if not taskid.id in self.request_dict:
                            self.request_dict[taskid.id] = EmbeddingInfo()
                        else:
                            old_assigned_centroid = self.request_dict[taskid.id].centroid_idx[-1]
                            old_centroid_distance = self.request_dict[taskid.id].centroid_distance[-1]

                            # find common centroids
                            common_centroids = np.intersect1d(old_assigned_centroid, assigned_centroid)

                            ordered_common_elements = [x for x in old_assigned_centroid if x in common_centroids]
                            idx_old = [np.where(old_assigned_centroid == x)[0][0] for x in ordered_common_elements]
                            idx_new = [np.where(assigned_centroid == x)[0][0] for x in ordered_common_elements]


                            old_query_emb = self.request_dict[taskid.id].query_emb

                            cid_new_no_overlapped = [x for x in assigned_centroid if x not in common_centroids]
                            cid_new_no_overlapped_id = [i for i, x in enumerate(assigned_centroid) if x not in common_centroids]
                            cdist_test = []
                            for cid in cid_new_no_overlapped:
                                cdist_test.append(fvec_L2sqr(query_emb, centroids[cid]))
                            cdist_test = []
                            for cid in cid_new_no_overlapped:
                                cdist_test.append(fvec_L2sqr(old_query_emb, centroids[cid]))

                            delta_vector = query_emb - self.request_dict[taskid.id].query_emb
                            cangle_test = []
                            
                            for cid in cid_new_no_overlapped:
                                query_centoid_delta = centroids[cid] - old_query_emb
                                cangle_test.append(fvec_inner_product(delta_vector[0], query_centoid_delta[0]))

                            cdist_test = []
                            for cid in cid_new_no_overlapped_id:
                                cdist_test.append(cluster_min_distance[cid])

                            dist_old = old_centroid_distance[idx_old]
                            dist_new = centroid_distance[idx_new]

                            
                            diff_1 = np.array(dist_new) - np.array(dist_old)
                            diff_2 = np.array(centroid_distance)[idx_new] - np.array(old_centroid_distance)[idx_old]
        
                            mask_1 = diff_1 > 0
                            mask_2 = diff_2 > 0

                            self.total_iter_clusters += len(old_centroid_distance)
                            self.total_overlap_clusters += len(mask_1)
                            self.total_far_clusters += np.sum(mask_1)
                            self.total_far_dist += np.sum(mask_1 & mask_2)

                            new_old_query_dist = fvec_L2sqr(np.array(query_emb), np.array(old_query_emb))


                            target_cluster = []
                            for min_cid, min_dist in enumerate(cluster_min_distance):
                                if min_dist <= last_topk_score:
                                    target_cluster.append(assigned_centroid[min_cid])
                            overlapped_useful_cluster_number = 0
                            for cluster in target_cluster:
                                if cluster in old_assigned_centroid:
                                    overlapped_useful_cluster_number += 1
                            in_old_centroid = False
                            if overlapped_useful_cluster_number == len(target_cluster):
                                in_old_centroid = True
                                self.in_old_centroid_set += 1
                                self.in_old_centroid_set_list.append(new_old_query_dist)
                            self.overlapped_rate.append(overlapped_useful_cluster_number / len(target_cluster))
                            

                            old_batch_idx = self.request_dict[taskid.id].doc_idx
                            old_flat_idxs = sum(old_batch_idx, [])
                            old_batch_results = load_docs(self.corpus, old_flat_idxs)
                            old_doc = []
                            for doc in old_batch_results:
                                old_doc.append(get_content(doc))

                            self.total_repeat_search += num
                            answer_in_doc = False
                            answer_in_query = False

                            old_search_scores, old_search_idxs = self.index.search(np.array(old_query_emb), k=20)
                            in_old_query_top20 = 0
                            for the_idx in batch_idx:
                                if the_idx in old_search_idxs:
                                    in_old_query_top20 += 1
                                    self.answer_in_old_query_search += 1
                                    self.answer_in_old_query_search_list.append(fvec_L2sqr(np.array(query_emb),
                                    np.array(old_query_emb)))
                                else:
                                    self.answer_not_in_old_query_search_list.append(fvec_L2sqr(np.array(query_emb),
                                    np.array(old_query_emb)))

                            if in_old_query_top20 == num:
                                answer_in_query = True
        
                            old_dist_debug, old_centroid_debug = self.index.quantizer.search(np.array(old_query_emb), self.config.nprobe)
                            if hasattr(self.index, 'search_with_cluster_id'):
                                old_search_scores, old_search_idxs, old_cluster_min, _ = self.index.search_with_cluster_id(np.array(old_query_emb), k=self.larger_topk)
                            else:
                                old_search_scores, old_search_idxs = self.index.search(np.array(old_query_emb), k=self.larger_topk)
                                old_cluster_min = None

                            last_topk_score = old_search_scores[0][-1]
                            old_assigned_centroid_top20 = []
                            if old_cluster_min is not None:
                                for old_cluster_min_distance in old_cluster_min:
                                    for min_cid, min_dist in enumerate(old_cluster_min_distance):
                                        if min_dist <= last_topk_score:
                                            old_assigned_centroid_top20.append(old_assigned_centroid[min_cid])
                            overlapped_useful_cluster_number = 0
                            for cluster in target_cluster:
                                if cluster in old_assigned_centroid_top20:
                                    overlapped_useful_cluster_number += 1

                            in_old_centroid_top20 = False
                            if overlapped_useful_cluster_number == len(target_cluster):
                                in_old_centroid_top20 = True
                                self.in_old_hit_centroid_top20 += 1
                                self.in_old_hit_centroid_top20_list.append(new_old_query_dist)
                            self.overlapped_rate_top20.append(overlapped_useful_cluster_number / len(target_cluster))

                            # old doc top20
                            in_old_doc_top20 = 0
                            for the_idx in batch_idx:
                                if the_idx in old_search_idxs:
                                    in_old_doc_top20 += 1
                                    self.answer_in_doc_search += 1
                                    self.answer_in_doc_search_list.append((1, largest_cluster_ranking))
                            if in_old_doc_top20 == len(batch_idx):
                                answer_in_doc = True
                                self.all_answer_in_doc += 1
                                self.all_answer_in_doc_list.append(new_old_query_dist)

                            
                            if in_old_centroid and not answer_in_doc and not answer_in_query:
                                self.in_old_centroid_but_not_in_local_buffer += 1
                            if in_old_centroid and (answer_in_doc or answer_in_query):
                                self.in_old_centroid_and_in_local_buffer += 1
                            if in_old_centroid_top20 and not answer_in_doc and not answer_in_query:
                                self.in_old_centroid_top20_but_not_in_local_buffer += 1
                            if in_old_centroid_top20 and (answer_in_doc or answer_in_query):
                                self.in_old_centroid_top20_and_in_local_buffer += 1
                            
                            if answer_in_doc and answer_in_query:
                                self.answer_in_both += 1

                            self.old_termination_point.append(largest_cluster_ranking + 1)
                            if answer_in_doc:
                                self.new_termination_point.append(0)
                                self.new_termination_point2.append(0)
                                self.new_termination_point3.append(0)
                            else:
                                self.new_termination_point3.append(largest_cluster_ranking + 1)

                                et_hit_centroid = set(old_assigned_centroid_top20)
                                et_nohit_centroid = set(old_assigned_centroid)
                                indices = np.arange(len(assigned_centroid))
                                sorted_indices = sorted(indices, key=lambda i: (0 if assigned_centroid[i] in et_hit_centroid else 1 if assigned_centroid[i] in et_nohit_centroid else 2))
                                sorted_assigned_centroid = assigned_centroid[sorted_indices]


                                sorted_largest = 0
                                for i, cluster_id in enumerate(sorted_assigned_centroid):
                                    if cluster_id in target_cluster:
                                        sorted_largest = i
                                self.new_termination_point.append(sorted_largest + 1)

                                sorted_indices = sorted(indices, key=lambda i: (0 if assigned_centroid[i] in et_hit_centroid else 1))
                                sorted_assigned_centroid = assigned_centroid[sorted_indices]

                                sorted_largest = 0
                                for i, cluster_id in enumerate(sorted_assigned_centroid):
                                    if cluster_id in target_cluster:
                                        sorted_largest = i
                                if new_old_query_dist < 0.3:
                                    self.new_termination_point2.append(sorted_largest + 1)
                                else:
                                    self.new_termination_point2.append(largest_cluster_ranking + 1)

                        self.request_dict[taskid.id].update(query_emb = [query_emb], 
                        centroid_idx = [assigned_centroid], 
                        centroid_distance = [centroid_distance], 
                        topk_score = [topk_score], 
                        largest_cluster = [largest_cluster_ranking],
                        doc_idx = [batch_idx])

            if (eval_cache):
                for batch_idx in batch_idxs:
                    for idxs in batch_idx[0:1]:
                        if (idxs in self.idxs_cache):
                            self.idxs_cache[idxs] += 1
                        else:
                            self.idxs_cache[idxs] = 1

        if return_score:
            return results, scores
        else:
            return results
    
    # NOTE: Pre-encoded batch search for the async controller.
    # Accepts embeddings already computed outside the search lock, avoiding the
    # encode step being serialized by _search_lock. Only the GPU search itself
    # (and result post-processing) requires the lock.
    # This is the async hot-path; eval_cache and return_embedding profiling are
    # intentionally omitted to keep latency minimal.
    def _batch_search_preencoded(
        self,
        embeddings: "np.ndarray",
        query_id_list: Optional[List[SchedulerRequest]],
        num: Optional[int],
        return_score: bool,
        query_list: Optional[List[str]] = None,
    ):
        if num is None:
            num = self.topk
        if query_id_list is None:
            query_id_list = []

        staged_result = self._dispatch_staged_preencoded(
            embeddings=embeddings,
            query_id_list=query_id_list,
            num=num,
            return_score=return_score,
            query_list=query_list,
        )
        if staged_result is not None:
            return staged_result

        batch_scores, batch_idxs = self.index.search(embeddings, k=num)

        batch_scores = batch_scores.tolist()
        batch_idxs = batch_idxs.tolist()

        flat_idxs = sum(batch_idxs, [])
        batch_results = load_docs(self.corpus, flat_idxs)
        batch_results = [
            batch_results[i * num: (i + 1) * num] for i in range(len(batch_idxs))
        ]

        if return_score:
            return batch_results, batch_scores
        return batch_results

    def show_inter_diff(self):
        inter_dis = []
        for taskid, request in self.request_dict.items():
            inter_dis.append(request.show_inter_stage_diff(taskid, metric = 1))
        logger.debug("[similarity] average inter dis %s", np.mean(inter_dis))
        logger.debug("[similarity] average top1 %s", np.mean(self.top1))
        logger.debug("[similarity] average top5 %s", np.mean(self.top5))
        logger.debug("[similarity] average top20 %s", np.mean(self.top20))

        logger.debug("average overlap rate %s", np.mean(self.overlapped_rate))
        logger.debug("average overlap rate top20 %s", np.mean(self.overlapped_rate_top20))
        count = np.sum(np.array(inter_dis) < 0.15)
        logger.debug("< 0.15, %s", count)

    def show_time_profile(self):
        logger.debug("Not implemented")

    def _add(self, query: str, return_centroid: bool = False, retrain: bool = False):
        """Add a document to the index. Not implemented."""
        raise NotImplementedError("_add is not implemented in FaissEngine")

    def _batch_add(self, query_list, return_centroid: bool = False, retrain: bool = False):
        """Batch add documents to the index. Not implemented."""
        raise NotImplementedError("_batch_add is not implemented in FaissEngine")
