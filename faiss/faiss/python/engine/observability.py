"""Periodic JSONL sampler for Faiss engine observability.

Captures four signal classes that aren't already on a persistent log path:

  - **swap events** (per-event, timestamped per call): each individual
    ``evict_ivf_lists`` / ``load_ivf_lists`` invocation, captured via a
    hook in ``gpu_wrappers`` — so auto-fetch, watermark eviction,
    chunk-aware load, compact drain+reload all appear as
    separate JSONL records with per-call timestamps
  - **resident deltas** (periodic): per-GPU list IDs that became
    GPU-resident or got evicted between two sampling ticks, derived from
    ``get_evicted_lists`` per shard; coarse correlate to the per-event
    log above, useful for cross-checks
  - **hit rate**: per-GPU IVF probe-weighted and list-count hit rates,
    derived from ``get_cluster_stats`` (probe_count by list_id)
    intersected with the resident set
  - **chunk state**: per-GPU pool fragmentation snapshot (free_bytes
    per chunk)

Plus an externally-driven hook for compact (defrag) results, so that every
``engine.compact()`` invocation lands in a 5th JSONL file alongside the
periodic snapshots.

Output: one JSONL file per signal class, daily-rotated by date stamp:

    <output_dir>/<basename>_swap_YYYYMMDD.jsonl          (per-event)
    <output_dir>/<basename>_resident_YYYYMMDD.jsonl      (periodic delta)
    <output_dir>/<basename>_hit_rate_YYYYMMDD.jsonl
    <output_dir>/<basename>_chunk_state_YYYYMMDD.jsonl
    <output_dir>/<basename>_compact_YYYYMMDD.jsonl
"""

from __future__ import annotations

import json
import logging
import os
import threading
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

import numpy as np

logger = logging.getLogger(__name__)


class EngineObservabilityLogger:
    """Background sampler + compact hook + per-event swap hook."""

    _DEFAULT_INTERVAL_S = 5.0

    def __init__(
        self,
        engine: Any,
        output_dir: Optional[str] = None,
        interval_s: float = _DEFAULT_INTERVAL_S,
        basename: Optional[str] = None,
        idle_pause_s: float = 5.0,
    ):
        self._engine = engine
        self._interval_s = max(0.1, float(interval_s))
        self._basename = basename or "faiss_obs"
        self._output_dir = Path(output_dir or os.getcwd())
        self._output_dir.mkdir(parents=True, exist_ok=True)

        self._shutdown_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._file_lock = threading.Lock()

        self._prev_resident_per_shard: Dict[int, Set[int]] = {}

        # Per-event swap buffer. Producers: any thread calling
        # evict_ivf_lists / load_ivf_lists. Consumer: sampler thread
        # (and shutdown drain). Keep the lock short — append-only.
        self._swap_buffer: List[Dict[str, Any]] = []
        self._swap_buffer_lock = threading.Lock()
        self._swap_hook_registered = False

        # Idle gating — when no arrivals/completions/pending for
        # ``idle_pause_s`` seconds, skip the periodic chunk_state /
        # hit_rate / resident tables. 0 disables the gate (always sample).
        # Swap events and compact records are unaffected.
        self._idle_pause_s = max(0.0, float(idle_pause_s))
        self._last_activity_ts = time.monotonic()
        self._last_arrival_count = -1        # -1 = "never read yet"
        self._last_completion_count = -1
        self._is_idle = False

    # ------------------------------------------------------------------
    # Lifecycle
    # ------------------------------------------------------------------

    def start(self) -> None:
        if self._thread is not None:
            return
        # Register the per-event swap hook in gpu_wrappers. Does not throw
        # when the wrapper module isn't importable (keeps sampler
        # independent of GPU build).
        try:
            from .. import gpu_wrappers  # type: ignore
            if hasattr(gpu_wrappers, "set_swap_event_hook"):
                gpu_wrappers.set_swap_event_hook(self._on_swap_event)
                self._swap_hook_registered = True
        except Exception as exc:
            logger.debug("[OBS] swap hook registration skipped: %s", exc)

        self._thread = threading.Thread(
            target=self._loop, name="faiss-obs-sampler", daemon=True,
        )
        self._thread.start()
        logger.info(
            "[OBS] EngineObservabilityLogger started: dir=%s interval=%.1fs "
            "basename=%s swap_hook=%s idle_pause=%.1fs",
            self._output_dir, self._interval_s, self._basename,
            self._swap_hook_registered, self._idle_pause_s,
        )

    def shutdown(self, timeout: float = 3.0) -> None:
        # Unregister hook first so no more events queue while we drain.
        if self._swap_hook_registered:
            try:
                from .. import gpu_wrappers  # type: ignore
                gpu_wrappers.set_swap_event_hook(None)
            except Exception:
                pass
            self._swap_hook_registered = False

        self._shutdown_event.set()
        t = self._thread
        if t is not None:
            t.join(timeout=timeout)
            self._thread = None
        # Final drain — any events buffered after the last tick.
        self._drain_swap_buffer()
        logger.info("[OBS] EngineObservabilityLogger stopped")

    # ------------------------------------------------------------------
    # Per-event swap hook (called from caller thread of evict/load)
    # ------------------------------------------------------------------

    def _on_swap_event(
        self,
        op: str,
        list_ids: Any,
        result: Any,
        caller: str = "",
    ) -> None:
        ts = time.time()
        ids = self._normalize_list_ids(list_ids)
        total_bytes, per_list_bytes = self._normalize_result_bytes(result, ids)
        rec = {
            "ts": ts,
            "op": op,
            "list_ids": ids,
            "n_lists": len(ids),
            "total_bytes": total_bytes,
            "per_list_bytes": per_list_bytes,
            "caller": caller,
        }
        with self._swap_buffer_lock:
            self._swap_buffer.append(rec)

    @staticmethod
    def _normalize_list_ids(list_ids: Any) -> List[int]:
        if list_ids is None:
            return []
        if np.isscalar(list_ids):
            return [int(list_ids)]
        try:
            return [int(x) for x in np.asarray(list_ids).ravel()]
        except Exception:
            # Iterate manually as a last resort.
            try:
                return [int(x) for x in list_ids]
            except Exception:
                return []

    @staticmethod
    def _normalize_result_bytes(
        result: Any, ids: List[int],
    ) -> Tuple[int, Optional[List[int]]]:
        if result is None:
            return 0, None
        if np.isscalar(result):
            return int(result), None
        try:
            arr = np.asarray(result).ravel()
            per = [int(x) for x in arr]
            return int(sum(per)), per
        except Exception:
            return 0, None

    def _drain_swap_buffer(self) -> None:
        with self._swap_buffer_lock:
            pending = self._swap_buffer
            self._swap_buffer = []
        if pending:
            self._append_jsonl("swap", pending)

    # ------------------------------------------------------------------
    # Compact hook (called from engine.compact() before return)
    # ------------------------------------------------------------------

    def record_compact(self, results: Optional[List[Dict[str, Any]]]) -> None:
        if not results:
            return
        ts = time.time()
        records = []
        for r in results:
            try:
                records.append({
                    "ts": ts,
                    "gpu_id": int(r.get("gpu_id", -1)),
                    "drain_chunks": list(r.get("drain_chunks") or []),
                    "lists_moved": int(r.get("lists_moved", 0)),
                    "bytes_moved": int(r.get("bytes_moved", 0)),
                    "fully_free_chunks_after": int(r.get("fully_free_chunks_after", 0)),
                    "skipped_reason": r.get("skipped_reason"),
                })
            except Exception as exc:
                logger.debug("[OBS] compact record skipped: %s", exc)
        self._append_jsonl("compact", records)

    # ------------------------------------------------------------------
    # Sampling loop
    # ------------------------------------------------------------------

    def _loop(self) -> None:
        while not self._shutdown_event.wait(timeout=self._interval_s):
            try:
                self._tick()
            except Exception as exc:
                logger.warning("[OBS] sampling tick failed: %s", exc)
        # Drain swap buffer one more time on exit (before shutdown() joins).
        self._drain_swap_buffer()

    def _tick(self) -> None:
        # Drain per-event buffer first so swap events are close to their
        # wall-clock time in the file (not delayed by a full tick).
        self._drain_swap_buffer()

        now_mono = time.monotonic()
        if self._is_active_now():
            self._last_activity_ts = now_mono
            if self._is_idle:
                logger.info(
                    "[OBS] activity resumed, sampling enabled"
                )
                self._is_idle = False
        else:
            idle_for = now_mono - self._last_activity_ts
            if (
                self._idle_pause_s > 0
                and idle_for > self._idle_pause_s
                and not self._is_idle
            ):
                logger.info(
                    "[OBS] idle %.1fs — pausing chunk_state/hit_rate/"
                    "resident until next request",
                    idle_for,
                )
                self._is_idle = True

        # When paused, skip periodic records. Swap events already flushed;
        # compact events (if any) continue to land via record_compact().
        if self._is_idle:
            return

        ts = time.time()
        evicted_per_shard, owned_per_shard, _nlist = self._snapshot_shards()
        cluster_stats = self._snapshot_cluster_stats()

        resident_per_shard: Dict[int, Set[int]] = {}
        for sid, owned in owned_per_shard.items():
            ev = evicted_per_shard.get(sid, set())
            resident_per_shard[sid] = owned - ev

        resident_records = self._build_resident_records(ts, resident_per_shard)
        if resident_records:
            self._append_jsonl("resident", resident_records)
        self._prev_resident_per_shard = {
            sid: set(s) for sid, s in resident_per_shard.items()
        }

        hit_records = self._build_hit_rate_records(
            ts, resident_per_shard, owned_per_shard, cluster_stats,
        )
        if hit_records:
            self._append_jsonl("hit_rate", hit_records)

        chunk_records = self._build_chunk_state_records(ts)
        if chunk_records:
            self._append_jsonl("chunk_state", chunk_records)

    # ------------------------------------------------------------------
    # Activity probe — polls engine's in-process request counters.
    # ------------------------------------------------------------------

    def _is_active_now(self) -> bool:
        """True iff we saw new requests or pending work since last tick.

        Signals:
          - scheduler.pending_count() > 0 (work in queue or in-flight)
          - _serving_writer._arrival_count changed
          - _serving_writer._completion_count changed

        The counters are plain ints on the serving writer, updated under a
        lock held for microseconds; we read without the lock since the
        worst-case mis-count by one still preserves "changed ≠ 0".
        """
        engine = self._engine

        # In-flight / waiting work.
        try:
            ac = getattr(engine, "_async_controller", None)
            if ac is not None:
                sch = getattr(ac, "_scheduler", None)
                if sch is not None and hasattr(sch, "pending_count"):
                    if int(sch.pending_count()) > 0:
                        return True
        except Exception:
            pass

        # Arrival / completion deltas.
        try:
            sw = getattr(engine, "_serving_writer", None)
            if sw is not None:
                arrival = int(getattr(sw, "_arrival_count", 0) or 0)
                completion = int(getattr(sw, "_completion_count", 0) or 0)
                changed = False
                if self._last_arrival_count < 0:
                    # First observation — seed the counters without flagging
                    # activity, so a dormant engine starting with arrival>0
                    # (recovery from restart) doesn't spuriously count as
                    # "active". A later increment will trip us normally.
                    self._last_arrival_count = arrival
                    self._last_completion_count = completion
                else:
                    if arrival != self._last_arrival_count:
                        self._last_arrival_count = arrival
                        changed = True
                    if completion != self._last_completion_count:
                        self._last_completion_count = completion
                        changed = True
                if changed:
                    return True
        except Exception:
            pass

        return False

    # ------------------------------------------------------------------
    # Snapshot helpers
    # ------------------------------------------------------------------

    def _snapshot_shards(
        self,
    ) -> Tuple[Dict[int, Set[int]], Dict[int, Set[int]], int]:
        evicted: Dict[int, Set[int]] = {}
        owned: Dict[int, Set[int]] = {}
        engine = self._engine
        try:
            import faiss as _faiss  # type: ignore
        except ImportError:
            return evicted, owned, 0
        if not hasattr(_faiss, "get_evicted_lists"):
            return evicted, owned, 0

        try:
            iter_shards = getattr(engine, "_iter_gpu_ivf_shards", None)
            shards = list(iter_shards()) if iter_shards else []
        except Exception:
            shards = []
        if not shards and getattr(engine, "index", None) is not None:
            shards = [engine.index]

        per_shard_lists = getattr(engine, "_list_ids_per_shard", None) or []
        nlist = 0
        idx = getattr(engine, "index", None)
        if idx is not None and hasattr(idx, "nlist"):
            try:
                nlist = int(idx.nlist)
            except Exception:
                nlist = 0

        for sid, shard in enumerate(shards):
            try:
                evicted[sid] = set(int(x) for x in _faiss.get_evicted_lists(shard))
            except Exception:
                evicted[sid] = set()
            if sid < len(per_shard_lists) and per_shard_lists[sid]:
                owned[sid] = set(int(x) for x in per_shard_lists[sid])
            elif len(shards) == 1 and nlist > 0:
                owned[sid] = set(range(nlist))
            else:
                owned[sid] = set()

        return evicted, owned, nlist

    def _snapshot_cluster_stats(self) -> Dict[int, Dict[str, int]]:
        engine = self._engine
        getter = getattr(engine, "get_cluster_stats", None)
        if getter is None:
            return {}
        try:
            return dict(getter())
        except Exception:
            return {}

    # ------------------------------------------------------------------
    # Record builders
    # ------------------------------------------------------------------

    def _build_resident_records(
        self,
        ts: float,
        resident_per_shard: Dict[int, Set[int]],
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for sid, resident in resident_per_shard.items():
            prev = self._prev_resident_per_shard.get(sid)
            if prev is None:
                # First tick — no diff to compute.
                continue
            loaded = sorted(resident - prev)
            evicted = sorted(prev - resident)
            if not loaded and not evicted:
                continue
            records.append({
                "ts": ts,
                "gpu_id": sid,
                "loaded_delta": loaded,
                "evicted_delta": evicted,
                "n_resident_after": len(resident),
            })
        return records

    def _build_hit_rate_records(
        self,
        ts: float,
        resident_per_shard: Dict[int, Set[int]],
        owned_per_shard: Dict[int, Set[int]],
        cluster_stats: Dict[int, Dict[str, int]],
    ) -> List[Dict[str, Any]]:
        records: List[Dict[str, Any]] = []
        for sid, owned in owned_per_shard.items():
            resident = resident_per_shard.get(sid, set())
            total_probes = 0
            resident_probes = 0
            for lid in owned:
                stats_entry = cluster_stats.get(lid)
                if not stats_entry:
                    continue
                pc = int(stats_entry.get("probe_count", 0))
                total_probes += pc
                if lid in resident:
                    resident_probes += pc
            probe_hit_rate = (
                (resident_probes / total_probes) if total_probes > 0 else None
            )
            list_count_hit_rate = (
                (len(resident) / len(owned)) if len(owned) > 0 else None
            )
            records.append({
                "ts": ts,
                "gpu_id": sid,
                "probe_weighted_hit_rate": probe_hit_rate,
                "list_count_hit_rate": list_count_hit_rate,
                "total_probes": total_probes,
                "resident_probes": resident_probes,
                "n_resident": len(resident),
                "n_owned": len(owned),
                "n_evicted": len(owned - resident),
            })
        return records

    def _build_chunk_state_records(self, ts: float) -> List[Dict[str, Any]]:
        engine = self._engine
        records: List[Dict[str, Any]] = []
        try:
            from .. import gpu_wrappers  # type: ignore
        except ImportError:
            return records
        if not hasattr(gpu_wrappers, "get_chunk_info"):
            return records

        resources = getattr(engine, "_gpu_resources", None) or []
        devices = getattr(engine, "_gpu_device_ids", None) or []
        if not resources or not devices:
            return records
        for res, dev in zip(resources, devices):
            try:
                chunks = gpu_wrappers.get_chunk_info(res, int(dev)) or []
            except Exception:
                chunks = []
            packed = []
            total_bytes = 0
            free_bytes = 0
            for c in chunks:
                tb = int(c.get("total_bytes", 0))
                fb = int(c.get("free_bytes", 0))
                total_bytes += tb
                free_bytes += fb
                packed.append({
                    "chunk_id": int(c.get("chunk_id", -1)),
                    "total_bytes": tb,
                    "free_bytes": fb,
                })
            frag_ratio = None
            if total_bytes > 0 and free_bytes > 0 and len(chunks) > 0:
                non_full_free = sum(
                    int(c.get("free_bytes", 0))
                    for c in chunks
                    if 0 < int(c.get("free_bytes", 0)) < int(c.get("total_bytes", 0))
                )
                frag_ratio = non_full_free / max(1, free_bytes)
            records.append({
                "ts": ts,
                "device_id": int(dev),
                "n_chunks": len(packed),
                "total_bytes": total_bytes,
                "free_bytes": free_bytes,
                "frag_ratio": frag_ratio,
                "chunks": packed,
            })
        return records

    # ------------------------------------------------------------------
    # File I/O
    # ------------------------------------------------------------------

    def _output_path(self, signal: str) -> str:
        ts = time.strftime("%Y%m%d")
        return str(self._output_dir / f"{self._basename}_{signal}_{ts}.jsonl")

    def _append_jsonl(self, signal: str, records: Iterable[Dict[str, Any]]) -> None:
        records = list(records)
        if not records:
            return
        path = self._output_path(signal)
        with self._file_lock:
            try:
                with open(path, "a", encoding="utf-8") as fh:
                    for r in records:
                        fh.write(json.dumps(r, separators=(",", ":"), default=str) + "\n")
            except Exception as exc:
                logger.debug("[OBS] append %s failed: %s", signal, exc)
