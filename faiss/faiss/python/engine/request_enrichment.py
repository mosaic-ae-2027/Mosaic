"""Per-request search/swap/budget accumulator for Faiss engine trace logging.

Captures the data Agentic Search experiments M4 / E3 / A2 / C1 require
(per-request probed lists, contributing top-k lists, GPU swap deltas, and
cross-component budget snapshots) without coupling them to the IO-bound
``_RequestTraceLogger`` or to the cluster-level ``EngineObservabilityLogger``.

Threading model
---------------
- A ContextVar (``_current_request_id``) holds the request_id of the search
  currently in flight on this asyncio task / thread.
- A central ``_live: dict[str, _Accumulator]`` is guarded by a single
  ``threading.Lock``. Recording methods read the ContextVar to find the
  right accumulator and mutate it under the lock.
- ``record_swap`` may be invoked from the gpu_wrappers swap event hook
  (potentially on a worker thread). ContextVar values propagate across
  ``loop.run_in_executor`` automatically (asyncio Tasks copy contextvars;
  the threadpool path also copies them via ``copy_context``).
- When the ContextVar is unset (no active request), recording methods are
  no-ops (INV-ENR-3).

Invariants
----------
See ``docs/exp_request_enrichment_AUDIT.md`` §3. Each invariant has a
matching ``test_inv_enr_<n>_*`` in ``tests/test_request_enrichment_buffer.py``.
"""

from __future__ import annotations

import contextvars
import logging
import threading
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence

logger = logging.getLogger(__name__)


# ContextVar holding the request_id currently being processed on this
# asyncio task / thread. Default ``None`` means "no active request"; the
# recording methods become no-ops (INV-ENR-3).
_current_request_id: contextvars.ContextVar[Optional[str]] = contextvars.ContextVar(
    "faiss_enrichment_current_request_id", default=None
)


@dataclass
class RequestEnrichment:
    """Frozen output of a request's begin→end window.

    Field names are stable per INV-ENR-8: downstream analyzers depend on
    them. Adding a field is fine; renaming or removing requires a Change
    log entry in ``docs/exp_request_enrichment_AUDIT.md`` §6.
    """

    request_id: str
    session_id: Optional[str] = None
    turn_id: Optional[int] = None
    probed_list_ids: List[int] = field(default_factory=list)
    contributing_list_ids: List[int] = field(default_factory=list)
    loaded_list_ids: List[int] = field(default_factory=list)
    evicted_list_ids: List[int] = field(default_factory=list)
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    budget_available_bytes: int = 0
    retrieval_gpu_used_bytes: int = 0
    llm_kv_used_bytes: int = 0
    probe_count: int = 0
    gpu_probe_count: int = 0
    cpu_fallback_probe_count: int = 0
    gpu_probe_fraction: float = 0.0
    search_path: str = "empty"
    batch_gpu_resident_lists: int = 0
    batch_cpu_cached_lists: int = 0
    pool_total_bytes: int = 0
    pool_free_bytes: int = 0
    pool_used_bytes: int = 0
    gpu_probe_count_by_source: Dict[str, int] = field(default_factory=dict)
    gpu_probe_fraction_by_source: Dict[str, float] = field(default_factory=dict)
    intra_session_gpu_probe_count: int = 0
    inter_session_gpu_probe_count: int = 0
    cold_gpu_probe_count: int = 0
    actual_probe_count: int = 0
    scheduler_hint_available: bool = False
    scheduler_hint_count: int = 0
    hint_ready_before_step: bool = False
    hint_source: str = "missing"


@dataclass
class _Accumulator:
    """Mutable internal accumulator. ``freeze()``-ed on ``end()``."""

    request_id: str
    session_id: Optional[str] = None
    turn_id: Optional[int] = None
    probed_list_ids: List[int] = field(default_factory=list)
    contributing_list_ids: List[int] = field(default_factory=list)
    loaded_list_ids: List[int] = field(default_factory=list)
    evicted_list_ids: List[int] = field(default_factory=list)
    h2d_bytes: int = 0
    d2h_bytes: int = 0
    budget_available_bytes: int = 0
    retrieval_gpu_used_bytes: int = 0
    llm_kv_used_bytes: int = 0
    probe_count: int = 0
    gpu_probe_count: int = 0
    cpu_fallback_probe_count: int = 0
    gpu_probe_fraction: float = 0.0
    search_path: str = "empty"
    batch_gpu_resident_lists: int = 0
    batch_cpu_cached_lists: int = 0
    pool_total_bytes: int = 0
    pool_free_bytes: int = 0
    pool_used_bytes: int = 0
    gpu_probe_count_by_source: Dict[str, int] = field(default_factory=dict)
    gpu_probe_fraction_by_source: Dict[str, float] = field(default_factory=dict)
    intra_session_gpu_probe_count: int = 0
    inter_session_gpu_probe_count: int = 0
    cold_gpu_probe_count: int = 0
    actual_probe_count: int = 0
    scheduler_hint_available: bool = False
    scheduler_hint_count: int = 0
    hint_ready_before_step: bool = False
    hint_source: str = "missing"

    def freeze(self) -> RequestEnrichment:
        return RequestEnrichment(
            request_id=self.request_id,
            session_id=self.session_id,
            turn_id=self.turn_id,
            probed_list_ids=list(self.probed_list_ids),
            contributing_list_ids=list(self.contributing_list_ids),
            loaded_list_ids=list(self.loaded_list_ids),
            evicted_list_ids=list(self.evicted_list_ids),
            h2d_bytes=self.h2d_bytes,
            d2h_bytes=self.d2h_bytes,
            budget_available_bytes=self.budget_available_bytes,
            retrieval_gpu_used_bytes=self.retrieval_gpu_used_bytes,
            llm_kv_used_bytes=self.llm_kv_used_bytes,
            probe_count=self.probe_count,
            gpu_probe_count=self.gpu_probe_count,
            cpu_fallback_probe_count=self.cpu_fallback_probe_count,
            gpu_probe_fraction=self.gpu_probe_fraction,
            search_path=self.search_path,
            batch_gpu_resident_lists=self.batch_gpu_resident_lists,
            batch_cpu_cached_lists=self.batch_cpu_cached_lists,
            pool_total_bytes=self.pool_total_bytes,
            pool_free_bytes=self.pool_free_bytes,
            pool_used_bytes=self.pool_used_bytes,
            gpu_probe_count_by_source=dict(self.gpu_probe_count_by_source),
            gpu_probe_fraction_by_source=dict(self.gpu_probe_fraction_by_source),
            intra_session_gpu_probe_count=self.intra_session_gpu_probe_count,
            inter_session_gpu_probe_count=self.inter_session_gpu_probe_count,
            cold_gpu_probe_count=self.cold_gpu_probe_count,
            actual_probe_count=self.actual_probe_count,
            scheduler_hint_available=bool(self.scheduler_hint_available),
            scheduler_hint_count=self.scheduler_hint_count,
            hint_ready_before_step=bool(self.hint_ready_before_step),
            hint_source=self.hint_source,
        )


class RequestEnrichmentBuffer:
    """ContextVar-keyed accumulator. Thread-safe for asyncio + executor mix."""

    def __init__(self) -> None:
        self._live: Dict[str, _Accumulator] = {}
        self._lock = threading.Lock()

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def begin(
        self,
        request_id: str,
        session_id: Optional[str] = None,
        turn_id: Optional[int] = None,
    ) -> contextvars.Token:
        """Bind the current task/thread to ``request_id`` and return a Token.

        The Token must be returned via ``end(request_id, token=...)``,
        normally inside a ``try/finally``. Passing ``None`` for token to
        ``end()`` is supported but loses the ability to restore the prior
        ContextVar value.
        """
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a non-empty string")
        acc = _Accumulator(request_id=request_id, session_id=session_id, turn_id=turn_id)
        with self._lock:
            # Tolerate begin() of an already-live id (e.g. replay scenarios)
            # by overwriting; the prior accumulator is dropped silently.
            self._live[request_id] = acc
        return _current_request_id.set(request_id)

    def end(
        self,
        request_id: str,
        token: Optional[contextvars.Token] = None,
    ) -> Optional[RequestEnrichment]:
        """Finalize and return the enrichment for ``request_id``.

        Side effects:
          * Removes the entry from ``_live`` (INV-ENR-1).
          * Resets the ContextVar via ``token`` if supplied; otherwise
            best-effort clears it when the current value still equals
            ``request_id``.
          * Returns ``None`` if the id was never ``begin()``-ed (defensive).
        """
        with self._lock:
            acc = self._live.pop(request_id, None)
        if token is not None:
            try:
                _current_request_id.reset(token)
            except (ValueError, LookupError):
                # Token came from a different Context (e.g. cross-thread
                # mismatch). Best-effort clear.
                _current_request_id.set(None)
        else:
            if _current_request_id.get(None) == request_id:
                _current_request_id.set(None)
        if acc is None:
            return None
        return acc.freeze()

    def is_active(self, request_id: str) -> bool:
        with self._lock:
            return request_id in self._live

    def active_count(self) -> int:
        with self._lock:
            return len(self._live)

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def _current_acc(self) -> Optional[_Accumulator]:
        rid = _current_request_id.get(None)
        if rid is None:
            return None
        with self._lock:
            return self._live.get(rid)

    def record_search(
        self,
        probed: Sequence[int],
        contributing: Sequence[int],
    ) -> None:
        """Record IVF list ids touched by a single search.

        ``probed`` is the nprobe lists actually scanned; ``contributing``
        is the subset whose vectors entered the final top-k.

        INV-ENR-3: no-op without an active request.
        INV-ENR-5: ``contributing`` must be a subset of ``probed``;
        violators are dropped with a single warning log line.
        """
        acc = self._current_acc()
        if acc is None:
            return
        probed_list = [int(x) for x in probed] if probed is not None else []
        contributing_list = (
            [int(x) for x in contributing] if contributing is not None else []
        )
        probed_set = set(probed_list)
        if contributing_list and not all(c in probed_set for c in contributing_list):
            extras = [c for c in contributing_list if c not in probed_set]
            logger.warning(
                "[ENR] INV-ENR-5 violation: contributing list ids contain "
                "entries outside probed set (request=%s, extras=%s); dropping.",
                acc.request_id,
                extras,
            )
            contributing_list = [c for c in contributing_list if c in probed_set]
        with self._lock:
            acc.probed_list_ids.extend(probed_list)
            acc.contributing_list_ids.extend(contributing_list)

    def record_swap(
        self,
        op: str,
        list_ids: Sequence[int],
        total_bytes: int,
        per_list_bytes: Optional[Sequence[int]] = None,
    ) -> None:
        """Record a GPU swap event attributed to the current request.

        ``op`` ∈ ``{"load", "evict"}``. Other values are logged at DEBUG and
        ignored. ``per_list_bytes`` is reserved for future use (kept in the
        signature so callers don't break when we wire it in).

        INV-ENR-3 / INV-ENR-9: no-op when no active request, or when the
        ContextVar still references an id that has already been ``end()``-ed.
        """
        del per_list_bytes  # reserved
        acc = self._current_acc()
        if acc is None:
            return
        ids = [int(x) for x in list_ids] if list_ids is not None else []
        nbytes = int(total_bytes or 0)
        with self._lock:
            if op == "load":
                acc.loaded_list_ids.extend(ids)
                acc.h2d_bytes += nbytes
            elif op == "evict":
                acc.evicted_list_ids.extend(ids)
                acc.d2h_bytes += nbytes
            else:
                logger.debug("[ENR] record_swap: unknown op=%r; ignoring", op)

    def snapshot_budget(
        self,
        budget_available_bytes: int = 0,
        retrieval_gpu_used_bytes: int = 0,
        llm_kv_used_bytes: int = 0,
    ) -> None:
        """Pin cross-component budget on the current request (last-writer-wins).

        Typical caller invokes this once near the start of the search path,
        right after reading the SHM mem-info segments.
        """
        acc = self._current_acc()
        if acc is None:
            return
        with self._lock:
            acc.budget_available_bytes = int(budget_available_bytes or 0)
            acc.retrieval_gpu_used_bytes = int(retrieval_gpu_used_bytes or 0)
            acc.llm_kv_used_bytes = int(llm_kv_used_bytes or 0)


# ----------------------------------------------------------------------
# Process-wide hook used by gpu_wrappers (Phase 1b will wire this).
#
# When a buffer is registered, ``notify_swap()`` forwards events to it. When
# unregistered (default), ``notify_swap()`` is an O(1) no-op so the
# zero-overhead path stipulated by INV-ENR-7 is preserved when async tracing
# is disabled.
# ----------------------------------------------------------------------

_global_buffer: Optional[RequestEnrichmentBuffer] = None
_global_buffer_lock = threading.Lock()


def set_global_buffer(buf: Optional[RequestEnrichmentBuffer]) -> None:
    """Install or clear the process-wide enrichment buffer.

    Engine instantiation should call this iff
    ``async_trace_enabled=True`` so that swap events emitted from
    gpu_wrappers can find the buffer; passing ``None`` restores the
    zero-overhead path (INV-ENR-7).
    """
    global _global_buffer
    with _global_buffer_lock:
        _global_buffer = buf


def get_global_buffer() -> Optional[RequestEnrichmentBuffer]:
    with _global_buffer_lock:
        return _global_buffer


def notify_swap(
    op: str,
    list_ids: Sequence[int],
    total_bytes: int,
    per_list_bytes: Optional[Sequence[int]] = None,
) -> None:
    """Forward a swap event to the registered buffer (no-op when none)."""
    buf = get_global_buffer()
    if buf is None:
        return
    buf.record_swap(op, list_ids, total_bytes, per_list_bytes)


__all__ = [
    "RequestEnrichment",
    "RequestEnrichmentBuffer",
    "set_global_buffer",
    "get_global_buffer",
    "notify_swap",
]
