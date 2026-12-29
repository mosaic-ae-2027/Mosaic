from __future__ import annotations

from abc import ABC, abstractmethod
from collections import deque
from concurrent.futures import Future
from dataclasses import dataclass, field
import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Deque, Dict, FrozenSet, List, Optional, TYPE_CHECKING

if TYPE_CHECKING:
    # NOTE: B3: typing-only import for the optional enrichment
    # parameter on _RequestTraceLogger.record(). Avoids any runtime cost on
    # the hot trace-recording path; importing eagerly would also create a
    # circular dependency since request_enrichment is part of the same
    # engine package that imports scheduler.
    from .request_enrichment import RequestEnrichment


class SchedulerError(RuntimeError):
    pass


# NOTE: Runtime context snapshot passed to scheduler at each step.
# Enables IVF-aware scheduling strategies without coupling SchedulerRequest
# creation to GPU state. All existing schedulers safely ignore this context.
@dataclass
class SchedulingContext:
    now: float
    # frozenset of IVF list IDs currently resident on GPU; None = unavailable
    gpu_resident_list_ids: Optional[FrozenSet[int]] = None
    # Per-list backend stats snapshot: {list_id: {probe_count, last_probe_ts}}
    cluster_stats: Optional[Dict[int, Dict[str, int]]] = None
    # Lazy cluster hints: {request.id: np.ndarray(shape=[nprobe_hint])}
    # Populated by _AsyncBatchingController during idle windows.
    cluster_hints: Optional[Dict[str, Any]] = None


@dataclass(frozen=True)
class SchedulerRequest:
    id: str
    query: str
    num: Optional[int]
    return_score: bool
    enqueue_time: float
    source_id: str
    future: Future
    session_id: Optional[str] = None


@dataclass
class RequestTiming:
    """Mutable lifecycle timing companion for SchedulerRequest.

    Stored in a WeakKeyDictionary keyed by SchedulerRequest identity
    so that the frozen request dataclass contract is preserved.
    """

    arrival_time: float = 0.0
    enqueue_time: float = 0.0
    processing_start_time: float = 0.0
    processing_end_time: float = 0.0
    feedback_end_time: float = 0.0
    batch_size: int = 0
    batch_encode_us: int = 0
    batch_search_lock_wait_us: int = 0
    batch_search_us: int = 0
    batch_postprocess_us: int = 0
    batch_total_us: int = 0
    scheduler_info: Dict[str, Any] = field(default_factory=dict)


class _RequestTraceLogger:
    """Ring-buffered async JSONL trace logger for per-request lifecycle timing.

    Thread-safe for producers (controller loop) and consumer (flush thread).
    """

    _DEFAULT_BUFFER_SIZE = 4096
    _DEFAULT_FLUSH_INTERVAL_S = 1.0

    def __init__(
        self,
        output_dir: Optional[str] = None,
        buffer_size: int = _DEFAULT_BUFFER_SIZE,
        flush_interval_s: float = _DEFAULT_FLUSH_INTERVAL_S,
        basename: Optional[str] = None,
    ):
        self._buffer: Deque[dict] = deque(maxlen=int(buffer_size))
        self._lock = threading.Lock()
        self._flush_interval_s = float(flush_interval_s)
        self._shutdown_event = threading.Event()
        self._flush_thread: Optional[threading.Thread] = None
        self._basename = basename or os.environ.get("FAISS_TRACE_BASENAME")
        self._output_path = self._resolve_output_path(output_dir, self._basename)

    @staticmethod
    def _resolve_output_path(output_dir: Optional[str], basename: Optional[str] = None) -> str:
        base = Path(output_dir or os.getcwd())
        base.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d")
        if basename:
            return str(base / f"{basename}_{ts}.jsonl")
        return str(base / f"faiss_request_trace_{ts}.jsonl")

    def start(self) -> None:
        if self._flush_thread is not None:
            return
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        self._shutdown_event.set()
        if self._flush_thread is not None:
            self._flush_thread.join(timeout=timeout)
            self._flush_thread = None
        self._drain()

    def record(
        self,
        timing: RequestTiming,
        request: SchedulerRequest,
        session_priority: Optional[float] = None,
        enrichment: Optional["RequestEnrichment"] = None,
    ) -> None:
        """Append a completed trace record to the ring buffer.

        ``session_priority`` is the scheduler's last-computed priority for the
        request's session, used for offline fairness analysis. Optional —
        non-session-aware schedulers leave it as None.

        ``enrichment`` carries per-request search/swap/budget meta produced by
        ``RequestEnrichmentBuffer`` (see docs/exp_request_enrichment_AUDIT.md).
        When ``None``, the JSONL line is byte-equivalent to the pre-Phase-1b
        baseline (INV-ENR-4 backward compatibility).
        """
        if timing.processing_start_time == 0.0 or timing.processing_end_time == 0.0:
            return

        queue_wait_us = int(
            (timing.processing_start_time - timing.enqueue_time) * 1_000_000
        )
        processing_us = int(
            (timing.processing_end_time - timing.processing_start_time) * 1_000_000
        )
        feedback_us = 0
        total_us = queue_wait_us + processing_us
        if timing.feedback_end_time > 0.0:
            feedback_us = int(
                (timing.feedback_end_time - timing.processing_end_time) * 1_000_000
            )
            total_us = int(
                (timing.feedback_end_time - timing.arrival_time) * 1_000_000
            )

        record = {
            "trace_id": request.id,
            "session_id": request.session_id,
            "source_id": request.source_id,
            "arrival_time": timing.arrival_time,
            "enqueue_time": timing.enqueue_time,
            "processing_start_time": timing.processing_start_time,
            "processing_end_time": timing.processing_end_time,
            "feedback_end_time": timing.feedback_end_time
            if timing.feedback_end_time > 0.0
            else None,
            "latency_us": {
                "queue_wait_us": queue_wait_us,
                "processing_us": processing_us,
                "feedback_us": feedback_us,
                "total_us": total_us,
            },
        }
        if timing.batch_total_us > 0:
            record["batch_timing_us"] = {
                "batch_size": int(timing.batch_size),
                "encode_us": int(timing.batch_encode_us),
                "search_lock_wait_us": int(timing.batch_search_lock_wait_us),
                "search_us": int(timing.batch_search_us),
                "postprocess_us": int(timing.batch_postprocess_us),
                "total_us": int(timing.batch_total_us),
            }
        if session_priority is not None:
            record["session_priority"] = float(session_priority)
        if timing.scheduler_info:
            record["scheduler"] = dict(timing.scheduler_info)
        if enrichment is not None:
            # NOTE: B3: merge enrichment under "search" key. Field
            # names are stable per INV-ENR-8; downstream analyzers depend on
            # them. Adding fields is fine; renaming/removing requires an entry
            # in docs/exp_request_enrichment_AUDIT.md §6.
            record["search"] = {
                "probed_list_ids": list(enrichment.probed_list_ids),
                "contributing_list_ids": list(enrichment.contributing_list_ids),
                "loaded_list_ids": list(enrichment.loaded_list_ids),
                "evicted_list_ids": list(enrichment.evicted_list_ids),
                "h2d_bytes": int(enrichment.h2d_bytes),
                "d2h_bytes": int(enrichment.d2h_bytes),
                "budget_available_bytes": int(enrichment.budget_available_bytes),
                "retrieval_gpu_used_bytes": int(enrichment.retrieval_gpu_used_bytes),
                "llm_kv_used_bytes": int(enrichment.llm_kv_used_bytes),
                "probe_count": int(enrichment.probe_count),
                "gpu_probe_count": int(enrichment.gpu_probe_count),
                "cpu_fallback_probe_count": int(enrichment.cpu_fallback_probe_count),
                "gpu_probe_fraction": float(enrichment.gpu_probe_fraction),
                "search_path": str(enrichment.search_path),
                "batch_gpu_resident_lists": int(enrichment.batch_gpu_resident_lists),
                "batch_cpu_cached_lists": int(enrichment.batch_cpu_cached_lists),
                "pool_total_bytes": int(enrichment.pool_total_bytes),
                "pool_free_bytes": int(enrichment.pool_free_bytes),
                "pool_used_bytes": int(enrichment.pool_used_bytes),
                "gpu_probe_count_by_source": dict(enrichment.gpu_probe_count_by_source),
                "gpu_probe_fraction_by_source": dict(
                    enrichment.gpu_probe_fraction_by_source
                ),
                "intra_session_gpu_probe_count": int(
                    enrichment.intra_session_gpu_probe_count
                ),
                "inter_session_gpu_probe_count": int(
                    enrichment.inter_session_gpu_probe_count
                ),
                "cold_gpu_probe_count": int(enrichment.cold_gpu_probe_count),
                "actual_probe_count": int(enrichment.actual_probe_count),
                "scheduler_hint_available": bool(
                    enrichment.scheduler_hint_available
                ),
                "scheduler_hint_count": int(enrichment.scheduler_hint_count),
                "hint_ready_before_step": bool(enrichment.hint_ready_before_step),
                "hint_source": str(enrichment.hint_source),
            }
        with self._lock:
            self._buffer.append(record)

    def _flush_loop(self) -> None:
        while not self._shutdown_event.wait(timeout=self._flush_interval_s):
            self._drain()

    def _drain(self) -> None:
        with self._lock:
            batch = list(self._buffer)
            self._buffer.clear()
        if not batch:
            return
        try:
            with open(self._output_path, "a", encoding="utf-8") as fh:
                for record in batch:
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def flush(self) -> None:
        """Force-drain the ring buffer to disk immediately."""
        self._drain()

    def rotate(self, basename: Optional[str] = None) -> None:
        """Flush current buffer and switch to a new output file."""
        self._drain()
        self._output_path = self._resolve_output_path(
            str(Path(self._output_path).parent),
            basename or self._basename,
        )


class _ScheduleProfileLogger:
    """Buffered JSONL event logger for scheduler and swap profiling.

    This deliberately mirrors _RequestTraceLogger's low-overhead shape but
    writes arbitrary batch/list-swap profile events instead of per-request
    lifecycle rows.
    """

    _DEFAULT_BUFFER_SIZE = 4096
    _DEFAULT_FLUSH_INTERVAL_S = 1.0

    def __init__(
        self,
        output_path: Optional[str] = None,
        buffer_size: int = _DEFAULT_BUFFER_SIZE,
        flush_interval_s: float = _DEFAULT_FLUSH_INTERVAL_S,
    ):
        path = Path(output_path or os.path.join(os.getcwd(), "schedule_profile.jsonl"))
        path.parent.mkdir(parents=True, exist_ok=True)
        self._output_path = str(path)
        self._buffer: Deque[dict] = deque(maxlen=int(buffer_size))
        self._lock = threading.Lock()
        self._flush_interval_s = float(flush_interval_s)
        self._shutdown_event = threading.Event()
        self._flush_thread: Optional[threading.Thread] = None

    @property
    def output_path(self) -> str:
        return self._output_path

    def start(self) -> None:
        if self._flush_thread is not None:
            return
        self._flush_thread = threading.Thread(target=self._flush_loop, daemon=True)
        self._flush_thread.start()

    def shutdown(self, timeout: float = 5.0) -> None:
        self._shutdown_event.set()
        if self._flush_thread is not None:
            self._flush_thread.join(timeout=timeout)
            self._flush_thread = None
        self._drain()

    def record(self, event: Dict[str, Any]) -> None:
        if not event:
            return
        row = dict(event)
        row.setdefault("ts", time.time())
        row.setdefault("steady_ts", time.monotonic())
        with self._lock:
            self._buffer.append(row)

    def _flush_loop(self) -> None:
        while not self._shutdown_event.wait(timeout=self._flush_interval_s):
            self._drain()

    def _drain(self) -> None:
        with self._lock:
            batch = list(self._buffer)
            self._buffer.clear()
        if not batch:
            return
        try:
            with open(self._output_path, "a", encoding="utf-8") as fh:
                for record in batch:
                    fh.write(json.dumps(record, separators=(",", ":")) + "\n")
        except Exception:
            pass

    def flush(self) -> None:
        self._drain()


# NOTE: Mixin: shared peek-unhinted-requests implementation.
# All non-segregated schedulers (FIFO/RR/Priority/IvfAffinity/SessionFair) share
# the same logic: walk pending queues and return up to `limit` requests whose id
# is not yet in the hints cache. Each scheduler exposes its queues via
# `_iter_pending_requests()`.
class _QueuePeekMixin:
    def peek_unhinted_requests(
        self,
        hints_dict: Dict[str, Any],
        limit: int,
    ) -> List[SchedulerRequest]:
        result: List[SchedulerRequest] = []
        with self._lock:
            for r in self._iter_pending_requests():
                if r.id not in hints_dict:
                    result.append(r)
                if len(result) >= limit:
                    break
        return result

    def _iter_pending_requests(self):
        raise NotImplementedError


# NOTE: Mixin: GPU-cache-affinity batch reordering.
# Reorders a formed batch so that requests whose cluster hints overlap most
# with `gpu_resident_list_ids` execute first, allowing GPU to pipeline cold-list
# fetching with computation. Safe fallback: returns batch unchanged when context
# or hints are unavailable.
class _IvfAffinityMixin:
    _AGENT_LOCALITY_WEIGHT = 2.0
    _BATCH_OVERLAP_WEIGHT = 0.05
    _RESIDENT_AFFINITY_WEIGHT = 1.0
    _FAIRNESS_WEIGHT = 0.001

    def before_dispatch(
        self,
        batch: List["SchedulerRequest"],
        context: Optional["SchedulingContext"],
    ) -> List["SchedulerRequest"]:
        self._last_dispatch_scores = {}
        if context is None:
            return batch
        if not context.cluster_hints:
            return batch
        resident = context.gpu_resident_list_ids or frozenset()
        hints = context.cluster_hints
        hint_sets: Dict[str, FrozenSet[int]] = {}
        list_freq: Dict[int, int] = {}
        session_counts: Dict[str, int] = {}
        original_rank = {req.id: i for i, req in enumerate(batch)}
        now = float(getattr(context, "now", time.monotonic()))

        for req in batch:
            sid = req.session_id or f"src:{req.source_id}"
            session_counts[sid] = session_counts.get(sid, 0) + 1
            hint = hints.get(req.id)
            if hint is None:
                hint_sets[req.id] = frozenset()
                continue
            try:
                hset = frozenset(int(c) for c in hint if int(c) >= 0)
            except Exception:
                hset = frozenset()
            hint_sets[req.id] = hset
            for lid in hset:
                list_freq[lid] = list_freq.get(lid, 0) + 1

        def score_row(req: "SchedulerRequest") -> Dict[str, float]:
            hset = hint_sets.get(req.id, frozenset())
            resident_affinity = len(hset & resident) if resident else 0
            batch_overlap = sum(max(0, list_freq.get(lid, 0) - 1) for lid in hset)
            sid = req.session_id or f"src:{req.source_id}"
            agent_group_size = session_counts.get(sid, 1)
            # This is only an in-batch reorder signal. It keeps long-waiting
            # requests ahead when scores are close, but the session-fair pop
            # path remains the starvation boundary for choosing batch members.
            fairness = max(0.0, now - float(req.enqueue_time or now))
            agent_locality = float(max(0, agent_group_size - 1)) + (
                float(batch_overlap) / max(1.0, float(len(hset) or 1))
            )
            combined = (
                float(getattr(self, "_resident_affinity_weight", self._RESIDENT_AFFINITY_WEIGHT))
                * float(resident_affinity)
                + float(getattr(self, "_batch_overlap_weight", self._BATCH_OVERLAP_WEIGHT))
                * float(batch_overlap)
                + float(getattr(self, "_agent_locality_weight", self._AGENT_LOCALITY_WEIGHT))
                * float(agent_locality)
                + float(getattr(self, "_fairness_weight", self._FAIRNESS_WEIGHT))
                * fairness
            )
            return {
                "resident_affinity_score": float(resident_affinity),
                "batch_probe_overlap": float(batch_overlap),
                "batch_agent_group_size": float(agent_group_size),
                "agent_locality_score": float(agent_locality),
                "fairness_score": float(fairness),
                "combined_score": float(combined),
            }

        score_by_id = {req.id: score_row(req) for req in batch}
        self._last_dispatch_scores = score_by_id
        return sorted(
            batch,
            key=lambda req: (
                score_by_id.get(req.id, {}).get("combined_score", 0.0),
                score_by_id.get(req.id, {}).get("fairness_score", 0.0),
                -original_rank.get(req.id, 0),
            ),
            reverse=True,
        )

    def dispatch_score_snapshot(self) -> Dict[str, Dict[str, float]]:
        return dict(getattr(self, "_last_dispatch_scores", {}) or {})


# NOTE: Public alias for external use (kept stable).
IvfAffinityMixin = _IvfAffinityMixin


class BaseScheduler(ABC):
    def __init__(self, max_batch_size: int, max_wait_ms: int, step_interval_ms: int):
        if max_batch_size <= 0:
            raise ValueError("max_batch_size must be > 0")
        if max_wait_ms < 0:
            raise ValueError("max_wait_ms must be >= 0")
        if step_interval_ms < 0:
            raise ValueError("step_interval_ms must be >= 0")

        self._max_batch_size = max_batch_size
        self._max_wait_s = max_wait_ms / 1000.0
        self._step_interval_s = step_interval_ms / 1000.0
        self._next_step_ts = time.monotonic()
        self._lock = threading.Lock()

    @property
    def max_batch_size(self) -> int:
        return self._max_batch_size

    @property
    def max_wait_s(self) -> float:
        return self._max_wait_s

    @property
    def step_interval_s(self) -> float:
        return self._step_interval_s

    @abstractmethod
    def add_request(self, request: SchedulerRequest) -> None:
        raise NotImplementedError("add_request must be implemented")

    @abstractmethod
    def pending_count(self) -> int:
        raise NotImplementedError("pending_count must be implemented")

    @abstractmethod
    def _peek_oldest_enqueue_time(self) -> Optional[float]:
        raise NotImplementedError("_peek_oldest_enqueue_time must be implemented")

    def should_step(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.monotonic()
        # When step_interval_ms=0, skip the timestamp check to allow immediate stepping
        if self._step_interval_s > 0:
            if now < self._next_step_ts:
                return False
        if self.pending_count() == 0:
            return False
        oldest = self._peek_oldest_enqueue_time()
        if oldest is None:
            return False
        if self.pending_count() >= self._max_batch_size:
            return True
        # When max_wait_ms=0, we still need to respect step_interval_ms to allow batching.
        # If step_interval_ms=0, we require at least one step interval to have passed
        # since the oldest request was enqueued to allow multiple requests to accumulate.
        if self._max_wait_s == 0:
            # Use step_interval_ms as minimum wait time when max_wait_ms=0
            # This allows multiple requests submitted quickly to be batched together
            min_wait_s = max(self._step_interval_s, 0.001)  # At least 1ms
            return (now - oldest) >= min_wait_s
        return (now - oldest) >= self._max_wait_s

    # NOTE: step() accepts optional SchedulingContext for IVF-aware schedulers.
    # Context is ignored by default (FIFO/RR/Priority); IvfAffinityScheduler overrides hooks.
    def step(
        self,
        now: Optional[float] = None,
        context: Optional[SchedulingContext] = None,
    ) -> List[SchedulerRequest]:
        if now is None:
            now = time.monotonic()
        if not self.should_step(now):
            return []
        batch = self._pop_batch(now, self._max_batch_size)
        # Only update _next_step_ts if step_interval_ms > 0 to avoid timing issues
        if self._step_interval_s > 0:
            self._next_step_ts = now + self._step_interval_s
        else:
            # When step_interval_ms=0, set to current time to allow immediate next step
            self._next_step_ts = now
        return batch

    def flush(self) -> List[SchedulerRequest]:
        return self._pop_batch(time.monotonic(), self.pending_count())

    # NOTE: Hook: reorder/filter batch before GPU dispatch.
    # Override in IVF-aware subclasses to co-schedule cache-hot requests.
    # Default: passthrough (identity).
    def before_dispatch(
        self,
        batch: List[SchedulerRequest],
        context: Optional[SchedulingContext],
    ) -> List[SchedulerRequest]:
        return batch

    # NOTE: Hook: feedback after batch completes.
    # Override to update internal state (e.g., adaptive frequency tracking).
    # Default: no-op.
    def after_dispatch(
        self,
        batch: List[SchedulerRequest],
        context: Optional[SchedulingContext],
    ) -> None:
        pass

    # NOTE: Return up to `limit` pending requests without cluster hints.
    # Used by _AsyncBatchingController._maybe_precompute_hints() to lazily populate
    # cluster assignments during idle windows. Override for custom hint prioritization.
    def peek_unhinted_requests(
        self,
        hints_dict: Dict[str, Any],
        limit: int,
    ) -> List[SchedulerRequest]:
        return []

    @abstractmethod
    def _pop_batch(self, now: float, max_count: int) -> List[SchedulerRequest]:
        raise NotImplementedError("_pop_batch must be implemented")


class FifoScheduler(_QueuePeekMixin, BaseScheduler):
    def __init__(self, max_batch_size: int, max_wait_ms: int, step_interval_ms: int):
        super().__init__(max_batch_size, max_wait_ms, step_interval_ms)
        self._queue: Deque[SchedulerRequest] = deque()

    def add_request(self, request: SchedulerRequest) -> None:
        if request is None:
            raise ValueError("request must not be None")
        with self._lock:
            self._queue.append(request)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def _peek_oldest_enqueue_time(self) -> Optional[float]:
        with self._lock:
            return self._queue[0].enqueue_time if self._queue else None

    def _pop_batch(self, now: float, max_count: int) -> List[SchedulerRequest]:
        if max_count <= 0:
            return []
        batch: List[SchedulerRequest] = []
        with self._lock:
            while self._queue and len(batch) < max_count:
                batch.append(self._queue.popleft())
        return batch

    def _iter_pending_requests(self):
        return iter(self._queue)


class RoundRobinScheduler(_QueuePeekMixin, BaseScheduler):
    def __init__(self, max_batch_size: int, max_wait_ms: int, step_interval_ms: int):
        super().__init__(max_batch_size, max_wait_ms, step_interval_ms)
        self._queues: Dict[str, Deque[SchedulerRequest]] = {}
        self._source_order: Deque[str] = deque()

    def add_request(self, request: SchedulerRequest) -> None:
        if request is None:
            raise ValueError("request must not be None")
        with self._lock:
            if request.source_id not in self._queues:
                self._queues[request.source_id] = deque()
                self._source_order.append(request.source_id)
            self._queues[request.source_id].append(request)

    def pending_count(self) -> int:
        with self._lock:
            return sum(len(queue) for queue in self._queues.values())

    def _peek_oldest_enqueue_time(self) -> Optional[float]:
        with self._lock:
            oldest = None
            for queue in self._queues.values():
                if not queue:
                    continue
                ts = queue[0].enqueue_time
                if oldest is None or ts < oldest:
                    oldest = ts
            return oldest

    def _pop_batch(self, now: float, max_count: int) -> List[SchedulerRequest]:
        if max_count <= 0:
            return []
        batch: List[SchedulerRequest] = []
        with self._lock:
            while self._source_order and len(batch) < max_count:
                source_id = self._source_order.popleft()
                queue = self._queues.get(source_id)
                if not queue:
                    continue
                batch.append(queue.popleft())
                if queue:
                    self._source_order.append(source_id)
                else:
                    self._queues.pop(source_id, None)
        return batch

    def _iter_pending_requests(self):
        for q in self._queues.values():
            for r in q:
                yield r


class PriorityScheduler(_QueuePeekMixin, BaseScheduler):
    """Scheduler that prioritizes requests based on source_id priority.

    Higher priority values are served first. When multiple sources share the
    same priority, we fall back to FIFO ordering based on enqueue_time.
    """

    def __init__(
        self,
        max_batch_size: int,
        max_wait_ms: int,
        step_interval_ms: int,
        *,
        source_priorities: Optional[Dict[str, int]] = None,
        default_priority: int = 0,
    ):
        super().__init__(max_batch_size, max_wait_ms, step_interval_ms)
        self._queues: Dict[str, Deque[SchedulerRequest]] = {}
        self._source_priorities: Dict[str, int] = dict(source_priorities or {})
        self._default_priority = int(default_priority)

    def _get_priority(self, source_id: str) -> int:
        return int(self._source_priorities.get(source_id, self._default_priority))

    def add_request(self, request: SchedulerRequest) -> None:
        if request is None:
            raise ValueError("request must not be None")
        if request.source_id is None or request.source_id == "":
            raise ValueError("request.source_id must be a non-empty string")
        with self._lock:
            if request.source_id not in self._queues:
                self._queues[request.source_id] = deque()
            self._queues[request.source_id].append(request)

    def pending_count(self) -> int:
        with self._lock:
            return sum(len(queue) for queue in self._queues.values())

    def _peek_oldest_enqueue_time(self) -> Optional[float]:
        with self._lock:
            oldest = None
            for queue in self._queues.values():
                if not queue:
                    continue
                ts = queue[0].enqueue_time
                if oldest is None or ts < oldest:
                    oldest = ts
            return oldest

    def _pop_batch(self, now: float, max_count: int) -> List[SchedulerRequest]:
        if max_count <= 0:
            return []
        batch: List[SchedulerRequest] = []
        with self._lock:
            while self._queues and len(batch) < max_count:
                best_source_id: Optional[str] = None
                best_priority: Optional[int] = None
                best_enqueue: Optional[float] = None

                for source_id, queue in self._queues.items():
                    if not queue:
                        continue
                    prio = self._get_priority(source_id)
                    ts = queue[0].enqueue_time
                    if best_source_id is None:
                        best_source_id = source_id
                        best_priority = prio
                        best_enqueue = ts
                        continue
                    if prio > best_priority:
                        best_source_id = source_id
                        best_priority = prio
                        best_enqueue = ts
                    elif prio == best_priority and ts < best_enqueue:
                        best_source_id = source_id
                        best_priority = prio
                        best_enqueue = ts

                if best_source_id is None:
                    break

                queue = self._queues.get(best_source_id)
                if not queue:
                    # Queue may have been emptied between selection and access
                    self._queues.pop(best_source_id, None)
                    continue

                batch.append(queue.popleft())
                if not queue:
                    self._queues.pop(best_source_id, None)

        return batch

    def _iter_pending_requests(self):
        for q in self._queues.values():
            for r in q:
                yield r


# NOTE: IVF-aware scheduler: co-schedules requests whose needed
# IVF clusters overlap most with currently GPU-resident lists, reducing fetch
# overhead across consecutive batches.
#
# Batch formation is identical to FifoScheduler (FIFO). The scheduling advantage
# comes entirely from before_dispatch() (provided by _IvfAffinityMixin), which
# reorders the formed batch so that cache-hot requests execute first.
#
# Cluster hints are populated lazily by _AsyncBatchingController during idle
# windows. Requests without hints are sorted last but still included in the
# batch, ensuring no starvation.
class IvfAffinityScheduler(_IvfAffinityMixin, _QueuePeekMixin, BaseScheduler):
    def __init__(
        self,
        max_batch_size: int,
        max_wait_ms: int,
        step_interval_ms: int,
        *,
        hint_nprobe: int = 4,
    ):
        super().__init__(max_batch_size, max_wait_ms, step_interval_ms)
        self._queue: Deque[SchedulerRequest] = deque()
        # NOTE: hint_nprobe is read by _AsyncBatchingController
        # to set the nprobe for cheap quantizer.search hint precomputation.
        self.hint_nprobe = int(hint_nprobe)

    def add_request(self, request: SchedulerRequest) -> None:
        if request is None:
            raise ValueError("request must not be None")
        with self._lock:
            self._queue.append(request)

    def pending_count(self) -> int:
        with self._lock:
            return len(self._queue)

    def _peek_oldest_enqueue_time(self) -> Optional[float]:
        with self._lock:
            return self._queue[0].enqueue_time if self._queue else None

    def _pop_batch(self, now: float, max_count: int) -> List[SchedulerRequest]:
        if max_count <= 0:
            return []
        batch: List[SchedulerRequest] = []
        with self._lock:
            while self._queue and len(batch) < max_count:
                batch.append(self._queue.popleft())
        return batch

    def _iter_pending_requests(self):
        return iter(self._queue)

# NOTE: Per-session lifecycle bookkeeping for SessionFairScheduler.
# Stored by session_key (session_id when present, else source_id) so that
# requests without session_id degrade gracefully to per-source fairness.
@dataclass
class SessionState:
    last_completed: float
    in_flight: int = 0
    # Cached priority of the head-of-queue request, refreshed in _pop_batch.
    last_priority: float = 0.0


# NOTE: Session-level fair scheduler with anti-starvation aging.
#
# Goal: minimize agent end-to-end latency by ensuring (1) earlier-arriving
# sessions are served before later ones, (2) sessions whose head-of-queue
# request has been waiting too long get progressively boosted, (3) a single
# session cannot dominate the GPU by submitting many concurrent requests.
#
# Priority formula (higher = served first):
#   priority(session) = alpha * head_wait(session)
#                     + beta  * smooth_starvation_boost(session)
#                     - gamma * in_flight(session)
#
# Where:
#   head_wait(session)       = now - queue_head.enqueue_time (seconds)
#   starvation_boost         = min(
#       max(0, head_wait - starvation_threshold_s) / starvation_scale_s,
#       starvation_cap,
#   )
#   in_flight                = currently dispatched-but-not-completed requests
#
# This intentionally uses the queue head's wait time rather than session age:
# long-lived agent sessions should not permanently outrank fresh sessions after
# their previous work completed. The starvation term is continuous in seconds,
# so priority is independent of scheduler polling frequency.
#
# Combines with _IvfAffinityMixin to reorder the formed batch by GPU cache
# affinity (orthogonal: SessionFair decides who is in the batch, mixin decides
# the in-batch order).
class SessionFairScheduler(_IvfAffinityMixin, _QueuePeekMixin, BaseScheduler):
    def __init__(
        self,
        max_batch_size: int,
        max_wait_ms: int,
        step_interval_ms: int,
        *,
        alpha: float = 1.0,
        beta: float = 2.0,
        gamma: float = 0.5,
        starvation_threshold_s: float = 0.2,
        starvation_scale_s: Optional[float] = None,
        starvation_cap: int = 10,
        idle_session_timeout_s: float = 300.0,
        hint_nprobe: int = 4,
        max_sessions_per_batch: int = 0,
        resident_affinity_weight: float = 1.0,
        batch_overlap_weight: float = 0.05,
        agent_locality_weight: float = 2.0,
        fairness_weight: float = 0.001,
    ):
        super().__init__(max_batch_size, max_wait_ms, step_interval_ms)
        if alpha < 0 or beta < 0 or gamma < 0:
            raise ValueError("alpha, beta, gamma must be non-negative")
        if starvation_threshold_s <= 0:
            raise ValueError("starvation_threshold_s must be > 0")
        if starvation_scale_s is not None and starvation_scale_s <= 0:
            raise ValueError("starvation_scale_s must be > 0")
        if starvation_cap <= 0:
            raise ValueError("starvation_cap must be > 0")
        # NOTE: Agent-session burst control. When > 0, _pop_batch
        # stops once it has dispatched requests from this many DISTINCT
        # sessions, even if max_batch_size has more headroom. Prevents the
        # convoy effect where N agent sessions all unblock simultaneously
        # and re-converge on the next search batch. 0 = no cap (legacy).
        # See CLAUDE.md "Agent Session-aware scheduling" section.
        if max_sessions_per_batch < 0:
            raise ValueError("max_sessions_per_batch must be >= 0")

        self._alpha = float(alpha)
        self._beta = float(beta)
        self._gamma = float(gamma)
        self._starvation_threshold_s = float(starvation_threshold_s)
        self._starvation_scale_s = float(
            starvation_scale_s
            if starvation_scale_s is not None
            else starvation_threshold_s
        )
        self._starvation_cap = int(starvation_cap)
        self._idle_timeout_s = float(idle_session_timeout_s)
        self.hint_nprobe = int(hint_nprobe)
        self._max_sessions_per_batch = int(max_sessions_per_batch)
        self._resident_affinity_weight = float(resident_affinity_weight)
        self._batch_overlap_weight = float(batch_overlap_weight)
        self._agent_locality_weight = float(agent_locality_weight)
        self._fairness_weight = float(fairness_weight)

        # Per-session FIFO queues (key = session_key)
        self._queues: Dict[str, Deque[SchedulerRequest]] = {}
        self._sessions: Dict[str, SessionState] = {}

    @staticmethod
    def _session_key(request: SchedulerRequest) -> str:
        # Fall back to source_id when session_id is missing/empty so that
        # legacy callers receive per-source fairness rather than collapsing
        # into a single bucket.
        sid = request.session_id
        if sid is None or sid == "":
            return f"src:{request.source_id}"
        return f"sid:{sid}"

    def add_request(self, request: SchedulerRequest) -> None:
        if request is None:
            raise ValueError("request must not be None")
        key = self._session_key(request)
        with self._lock:
            queue = self._queues.get(key)
            if queue is None:
                queue = deque()
                self._queues[key] = queue
            queue.append(request)
            state = self._sessions.get(key)
            if state is None:
                self._sessions[key] = SessionState(
                    last_completed=request.enqueue_time,
                )

    def pending_count(self) -> int:
        with self._lock:
            return sum(len(q) for q in self._queues.values())

    def _peek_oldest_enqueue_time(self) -> Optional[float]:
        with self._lock:
            oldest: Optional[float] = None
            for q in self._queues.values():
                if not q:
                    continue
                ts = q[0].enqueue_time
                if oldest is None or ts < oldest:
                    oldest = ts
            return oldest

    def _compute_priority(
        self,
        key: str,
        state: SessionState,
        now: float,
        head_enqueue_time: float,
    ) -> float:
        head_wait = max(0.0, now - head_enqueue_time)
        overdue = max(0.0, head_wait - self._starvation_threshold_s)
        boost = min(
            overdue / self._starvation_scale_s,
            float(self._starvation_cap),
        )
        return (
            self._alpha * head_wait
            + self._beta * boost
            - self._gamma * float(state.in_flight)
        )

    def _session_cap_for_batch(self, max_count: int) -> int:
        return self._max_sessions_per_batch

    def _pop_batch(self, now: float, max_count: int) -> List[SchedulerRequest]:
        if max_count <= 0:
            return []
        batch: List[SchedulerRequest] = []
        # NOTE: Agent-session burst control. Track distinct
        # session keys dispatched so we can stop early if the configured
        # cap is reached (anti-convoy). 0 = no cap.
        seen_sessions: set = set()
        cap = self._session_cap_for_batch(max_count)
        with self._lock:
            while len(batch) < max_count:
                best_key: Optional[str] = None
                best_priority: float = float("-inf")
                best_enqueue: float = float("inf")

                for key, q in self._queues.items():
                    if not q:
                        continue
                    # If session-cap is in effect, skip session keys that are
                    # not already in seen_sessions once the cap is full.
                    if cap > 0 and len(seen_sessions) >= cap and key not in seen_sessions:
                        continue
                    state = self._sessions.get(key)
                    if state is None:
                        continue
                    head_ts = q[0].enqueue_time
                    prio = self._compute_priority(key, state, now, head_ts)
                    state.last_priority = prio
                    if (
                        prio > best_priority
                        or (prio == best_priority and head_ts < best_enqueue)
                    ):
                        best_key = key
                        best_priority = prio
                        best_enqueue = head_ts

                if best_key is None:
                    break

                queue = self._queues[best_key]
                req = queue.popleft()
                batch.append(req)
                seen_sessions.add(best_key)

                state = self._sessions[best_key]
                state.in_flight += 1

                if not queue:
                    del self._queues[best_key]

        return batch

    def after_dispatch(self, batch, context) -> None:
        # Decrement in_flight and refresh last_completed once a batch finishes.
        # Idle session GC piggybacks here to avoid a separate sweeper thread.
        if not batch:
            return
        now = time.monotonic()
        with self._lock:
            for req in batch:
                key = self._session_key(req)
                state = self._sessions.get(key)
                if state is None:
                    continue
                if state.in_flight > 0:
                    state.in_flight -= 1
                state.last_completed = now
            self._gc_idle_sessions_locked(now)

    def _gc_idle_sessions_locked(self, now: float) -> None:
        # Drop SessionState entries that are idle, have no in_flight work, and
        # no pending queue. Bounds memory under churn.
        stale = []
        for key, state in self._sessions.items():
            if state.in_flight > 0:
                continue
            if key in self._queues and self._queues[key]:
                continue
            if (now - state.last_completed) > self._idle_timeout_s:
                stale.append(key)
        for key in stale:
            self._sessions.pop(key, None)

    def _iter_pending_requests(self):
        for q in self._queues.values():
            for r in q:
                yield r

    # NOTE: Expose a snapshot of session priorities for trace logging
    # and observability. Returns {session_key: last_priority}. Cheap O(S) read.
    def session_priority_snapshot(self) -> Dict[str, float]:
        with self._lock:
            return {k: s.last_priority for k, s in self._sessions.items()}


class DynamicSessionFairSchedulerV1(SessionFairScheduler):
    """Session-fair scheduler with backlog-driven dynamic batch sizing.

    Tag: ``dynamic_session_fair_v1``.

    The v1 policy assumes agent retrieval is serial within a session, so a
    larger batch mainly means serving more distinct sessions per Faiss dispatch.
    It keeps SessionFairScheduler's priority/aging semantics, but adapts the
    batch target between ``min_batch_size`` and ``max_batch_size`` based on
    pending backlog, observed batch service time, and an optional latency guard.
    """

    strategy_tag = "dynamic_session_fair_v1"

    def __init__(
        self,
        max_batch_size: int,
        max_wait_ms: int,
        step_interval_ms: int,
        *,
        min_batch_size: int = 16,
        target_clear_time_s: float = 10.0,
        scale_up_step: int = 8,
        scale_down_factor: float = 0.75,
        backlog_high_ratio: float = 1.25,
        backlog_low_ratio: float = 0.25,
        latency_guard_s: float = 5.0,
        adjust_interval_batches: int = 2,
        latency_ewma_alpha: float = 0.3,
        arrival_ewma_alpha: float = 0.2,
        session_cap_fraction: float = 1.0,
        min_sessions_per_batch: int = 8,
        **session_fair_kwargs,
    ):
        if min_batch_size <= 0:
            raise ValueError("min_batch_size must be > 0")
        if max_batch_size < min_batch_size:
            raise ValueError("max_batch_size must be >= min_batch_size")
        if target_clear_time_s <= 0:
            raise ValueError("target_clear_time_s must be > 0")
        if scale_up_step <= 0:
            raise ValueError("scale_up_step must be > 0")
        if not 0.0 < scale_down_factor <= 1.0:
            raise ValueError("scale_down_factor must be in (0, 1]")
        if backlog_high_ratio <= 0:
            raise ValueError("backlog_high_ratio must be > 0")
        if backlog_low_ratio < 0:
            raise ValueError("backlog_low_ratio must be >= 0")
        if latency_guard_s <= 0:
            raise ValueError("latency_guard_s must be > 0")
        if adjust_interval_batches <= 0:
            raise ValueError("adjust_interval_batches must be > 0")
        if not 0.0 < latency_ewma_alpha <= 1.0:
            raise ValueError("latency_ewma_alpha must be in (0, 1]")
        if not 0.0 < arrival_ewma_alpha <= 1.0:
            raise ValueError("arrival_ewma_alpha must be in (0, 1]")
        if not 0.0 < session_cap_fraction <= 1.0:
            raise ValueError("session_cap_fraction must be in (0, 1]")
        if min_sessions_per_batch < 0:
            raise ValueError("min_sessions_per_batch must be >= 0")

        super().__init__(
            max_batch_size=max_batch_size,
            max_wait_ms=max_wait_ms,
            step_interval_ms=step_interval_ms,
            **session_fair_kwargs,
        )
        self._min_batch_size = int(min_batch_size)
        self._target_batch_size = int(min_batch_size)
        self._target_clear_time_s = float(target_clear_time_s)
        self._scale_up_step = int(scale_up_step)
        self._scale_down_factor = float(scale_down_factor)
        self._backlog_high_ratio = float(backlog_high_ratio)
        self._backlog_low_ratio = float(backlog_low_ratio)
        self._latency_guard_s = float(latency_guard_s)
        self._adjust_interval_batches = int(adjust_interval_batches)
        self._latency_ewma_alpha = float(latency_ewma_alpha)
        self._arrival_ewma_alpha = float(arrival_ewma_alpha)
        self._session_cap_fraction = float(session_cap_fraction)
        self._min_sessions_per_batch = int(min_sessions_per_batch)

        self._latency_ewma_s: Optional[float] = None
        self._arrival_rate_ewma: float = 0.0
        self._last_arrival_ts: Optional[float] = None
        self._completed_batches: int = 0
        self._batches_since_adjust: int = 0
        self._last_adjust_reason: str = "init"

    def add_request(self, request: SchedulerRequest) -> None:
        super().add_request(request)
        now = float(request.enqueue_time or time.monotonic())
        with self._lock:
            if self._last_arrival_ts is not None:
                dt = now - self._last_arrival_ts
                if dt > 0:
                    instant_rate = 1.0 / dt
                    if self._arrival_rate_ewma <= 0.0:
                        self._arrival_rate_ewma = instant_rate
                    else:
                        a = self._arrival_ewma_alpha
                        self._arrival_rate_ewma = (
                            a * instant_rate + (1.0 - a) * self._arrival_rate_ewma
                        )
            self._last_arrival_ts = now

    def current_target_batch_size(self) -> int:
        with self._lock:
            return int(self._target_batch_size)

    def dynamic_state_snapshot(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "strategy_tag": self.strategy_tag,
                "target_batch_size": int(self._target_batch_size),
                "min_batch_size": int(self._min_batch_size),
                "max_batch_size": int(self._max_batch_size),
                "latency_ewma_s": self._latency_ewma_s,
                "arrival_rate_ewma": float(self._arrival_rate_ewma),
                "completed_batches": int(self._completed_batches),
                "last_adjust_reason": self._last_adjust_reason,
            }

    def _session_cap_for_batch(self, max_count: int) -> int:
        dynamic_cap = int(math.ceil(max_count * self._session_cap_fraction))
        if self._min_sessions_per_batch > 0:
            dynamic_cap = max(dynamic_cap, self._min_sessions_per_batch)
        dynamic_cap = min(max_count, dynamic_cap)
        fixed_cap = self._max_sessions_per_batch
        if fixed_cap > 0:
            return min(dynamic_cap, fixed_cap)
        return dynamic_cap

    def should_step(self, now: Optional[float] = None) -> bool:
        if now is None:
            now = time.monotonic()
        if self._step_interval_s > 0 and now < self._next_step_ts:
            return False
        pending = self.pending_count()
        if pending == 0:
            return False
        oldest = self._peek_oldest_enqueue_time()
        if oldest is None:
            return False
        target = self.current_target_batch_size()
        if pending >= target:
            return True
        if self._max_wait_s == 0:
            min_wait_s = max(self._step_interval_s, 0.001)
            return (now - oldest) >= min_wait_s
        return (now - oldest) >= self._max_wait_s

    def step(
        self,
        now: Optional[float] = None,
        context: Optional[SchedulingContext] = None,
    ) -> List[SchedulerRequest]:
        if now is None:
            now = time.monotonic()
        if not self.should_step(now):
            return []
        target = self.current_target_batch_size()
        batch = self._pop_batch(now, target)
        if self._step_interval_s > 0:
            self._next_step_ts = now + self._step_interval_s
        else:
            self._next_step_ts = now
        return batch

    def after_dispatch(self, batch, context) -> None:
        if not batch:
            return
        end = time.monotonic()
        elapsed_s = None
        if context is not None:
            start = getattr(context, "now", None)
            if start is not None:
                elapsed_s = max(0.0, end - float(start))
        super().after_dispatch(batch, context)
        if elapsed_s is None or elapsed_s <= 0.0:
            return
        pending = self.pending_count()
        with self._lock:
            if self._latency_ewma_s is None:
                self._latency_ewma_s = elapsed_s
            else:
                a = self._latency_ewma_alpha
                self._latency_ewma_s = (
                    a * elapsed_s + (1.0 - a) * self._latency_ewma_s
                )
            self._completed_batches += 1
            self._batches_since_adjust += 1
            if self._batches_since_adjust >= self._adjust_interval_batches:
                self._adjust_target_locked(batch_size=len(batch), pending=pending)
                self._batches_since_adjust = 0

    def _adjust_target_locked(self, batch_size: int, pending: int) -> None:
        target = int(self._target_batch_size)
        latency = self._latency_ewma_s
        if latency is None or latency <= 0.0:
            return

        service_rate = max(1e-6, float(batch_size) / latency)
        net_rate = service_rate - max(0.0, self._arrival_rate_ewma)
        if pending <= 0:
            clear_time = 0.0
        elif net_rate <= 1e-6:
            clear_time = float("inf")
        else:
            clear_time = float(pending) / net_rate

        saturated = batch_size >= target
        high_backlog = pending >= max(
            self._min_batch_size,
            int(math.ceil(target * self._backlog_high_ratio)),
        )
        low_backlog = pending <= int(math.floor(target * self._backlog_low_ratio))
        latency_ok = latency <= self._latency_guard_s

        if (
            saturated
            and latency_ok
            and (high_backlog or clear_time > self._target_clear_time_s)
            and target < self._max_batch_size
        ):
            self._target_batch_size = min(
                self._max_batch_size,
                target + self._scale_up_step,
            )
            self._last_adjust_reason = (
                f"scale_up pending={pending} clear_time={clear_time:.3f}s"
            )
            return

        if target > self._min_batch_size and (
            latency > self._latency_guard_s
            or (low_backlog and clear_time < self._target_clear_time_s * 0.25)
        ):
            next_target = int(math.floor(target * self._scale_down_factor))
            self._target_batch_size = max(self._min_batch_size, next_target)
            self._last_adjust_reason = (
                f"scale_down pending={pending} latency={latency:.3f}s"
            )
            return

        self._last_adjust_reason = (
            f"hold pending={pending} latency={latency:.3f}s "
            f"clear_time={clear_time:.3f}s"
        )
