"""# VectorLiteRAG: faithful upstream-baseline adapter (refactored 2026-05-02).

Pipeline (mirrors VectorLiteRAG-AE/index/index_wrapper.py:382-460):
  embeddings → quantizer.search(total_nprobe) → assigned_centroids
   ↓ route_queries_vectorized (numpy; per (q, p) → shard or CPU via .imap)
   ↓ for each non-empty GPU shard: spawn threading.Thread → search_preassigned
   ↓ (parallel) main thread: CPU search_preassigned via engine._cpu_index
   ↓ optional dispatcher partial event (after CPU returns, before GPU joined)
   ↓ join GPU threads → merge_and_rerank (concat top-k, argsort)
   ↓ dispatcher final event
   ↓ SLO attainment update; trigger background repartition when below threshold

Removed (vs pre-refactor):
  - the legacy hot-list filtering layer (upstream paper has no such concept)
  - speculation module (upstream has none)
  - history reorder + topk persistence (upstream has none)
  - per-stage thread pool + per-routed-query serial loop
  - JSON/npz partition_artifacts schema (replaced by upstream .imap)

Added:
  - load .imap (upstream binary triplet format) at engine init
  - SLOAttainmentWindow + trigger_repartition_async (per upstream
    REFRESH_INTERVAL=1000 + threshold 0.9)
  - numpy-vectorized routing (replaces upstream's numba _ranks_and_group;
    keeps numba dependency out of our tree)
"""

from __future__ import annotations

import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from ..utils import load_docs
from .repartition import SLOAttainmentWindow, trigger_repartition_async
from .routing import merge_and_rerank, route_queries_vectorized
from .types import LiteragBatchStats, LiteragConfig


class LiteragSearchAdapter:
    """# VectorLiteRAG: upstream-equivalent (non-PQ) sharded search adapter."""

    def __init__(self, engine: Any, config: LiteragConfig):
        self._engine = engine
        self._config = config
        self._stats = LiteragBatchStats()
        self._keep_max = bool(
            faiss.is_similarity_metric(
                getattr(engine.index, "metric_type", faiss.METRIC_L2)
            )
        )
        # SLO monitoring (always on; lightweight)
        self._slo_window = SLOAttainmentWindow(
            window_size=int(config.repartition_interval),
            target_ms=float(config.slo_target_ms),
            threshold=float(config.slo_attainment_threshold),
        )
        self._repartition_in_flight: Optional[threading.Thread] = None
        self._repartition_lock = threading.Lock()

    def get_stats(self) -> Dict[str, Any]:
        snapshot = self._stats.as_dict()
        snapshot["slo_attainment_window"] = float(self._slo_window.attainment())
        return snapshot

    def search_preencoded(
        self,
        embeddings: np.ndarray,
        query_texts: Sequence[str],
        query_id_list: Optional[Sequence[Any]],
        num: int,
        return_score: bool,
    ):
        total_nprobe = int(getattr(self._engine.config, "nprobe", 0))
        self._config.validate(
            total_nprobe,
            getattr(self._engine, "_gpu_eviction_supported", None),
        )
        search_k = max(int(num), int(getattr(self._engine, "larger_topk", num)))
        nquery = int(embeddings.shape[0])

        t_total_start = time.perf_counter()

        # 1) Quantize → assigned centroids (per upstream index_wrapper.py:298)
        centroid_distances, assigned_centroids = self._engine.index.quantizer.search(
            embeddings, total_nprobe
        )

        # 2) Route via .imap-derived list_to_shard
        shards = list(self._engine._iter_gpu_ivf_shards())
        list_to_shard = list(getattr(self._engine, "_list_to_shard", []) or [])
        plan = route_queries_vectorized(
            assigned_centroids,
            centroid_distances,
            list_to_shard=list_to_shard,
            shard_count=len(shards),
        )
        self._stats.on_route_stats(
            routed_probe_count=plan.routed_probe_count,
            total_probe_slots=plan.total_probe_slots,
            skipped_shard_count=plan.skipped_shard_count,
        )

        # 3) Spawn per-shard GPU threads (long-lived per-batch; upstream-equivalent)
        gpu_results: List[Optional[Tuple[np.ndarray, np.ndarray]]] = [None] * len(shards)
        gpu_threads: List[threading.Thread] = []
        gpu_ms_holder = [0.0]
        gpu_ms_lock = threading.Lock()

        for sid, shard in enumerate(shards):
            route = plan.shard_routes.get(sid)
            if route is None or route.width == 0:
                continue
            t = threading.Thread(
                target=self._gpu_worker,
                args=(sid, shard, embeddings, search_k, route, gpu_results,
                      gpu_ms_holder, gpu_ms_lock),
                name=f"literag-gpu-shard-{sid}",
                daemon=False,
            )
            t.start()
            gpu_threads.append(t)

        # 4) Main-thread CPU search (parallel with GPU threads)
        cpu_d: Optional[np.ndarray] = None
        cpu_i: Optional[np.ndarray] = None
        cpu_ms = 0.0
        if plan.cpu_route.width > 0:
            cpu_index = getattr(self._engine, "_cpu_index", None)
            if cpu_index is None or not hasattr(cpu_index, "search_preassigned"):
                # Wait for GPU threads before raising to avoid leaks
                for t in gpu_threads:
                    t.join()
                raise RuntimeError(
                    "vectorliterag CPU fallback requires engine._cpu_index "
                    "with search_preassigned"
                )
            cpu_t0 = time.perf_counter()
            with self._temporary_index_nprobe(cpu_index, plan.cpu_route.width):
                cpu_d_raw, cpu_i_raw = cpu_index.search_preassigned(
                    embeddings,
                    search_k,
                    plan.cpu_route.centroids,
                    plan.cpu_route.distances,
                )
            cpu_d = np.asarray(cpu_d_raw, dtype=np.float32)
            cpu_i = np.asarray(cpu_i_raw, dtype=np.int64)
            cpu_ms = (time.perf_counter() - cpu_t0) * 1000.0

        # 5) Dispatcher partial event (after CPU finishes, before GPU joined;
        # mirrors upstream outQueue early-emit pattern at index_wrapper.py:462-506)
        if self._config.dispatcher_enabled and cpu_d is not None and cpu_i is not None:
            self._emit_partial(cpu_i[:, :num], cpu_d[:, :num])

        # 6) Join GPU threads
        for t in gpu_threads:
            t.join()

        # 7) Merge final result
        final_d, final_i = merge_and_rerank(
            cpu_d, cpu_i, gpu_results, search_k, keep_max=self._keep_max,
        )
        final_ids = np.asarray(final_i[:, :num], dtype=np.int64)
        final_scores = np.asarray(final_d[:, :num], dtype=np.float32)

        # 8) Dispatcher final event
        self._emit_final(final_ids, final_scores)

        # 9) Stats + per-stage timings
        self._stats.batches += 1
        self._stats.stage_searches += 1
        self._stats.on_stage_timing(cpu_ms=float(cpu_ms), gpu_ms=float(gpu_ms_holder[0]))

        # 10) SLO attainment update + repartition trigger
        latency_ms = (time.perf_counter() - t_total_start) * 1000.0
        self._slo_window.record(latency_ms)
        self._stats.slo_recorded_batches += 1
        self._stats.slo_attainment_last = float(self._slo_window.attainment())
        self._maybe_trigger_repartition()

        # 11) Optional residency snapshot
        if self._config.swap_stats_enabled:
            self._capture_residency_snapshot()

        # 12) Materialize docs and return
        flat_ids = final_ids.reshape(-1)
        batch_results = load_docs(self._engine.corpus, flat_ids)
        batch_results = [batch_results[i * num: (i + 1) * num] for i in range(nquery)]

        if return_score:
            return batch_results, final_scores.tolist()
        return batch_results

    # ---------- per-shard worker ----------

    def _gpu_worker(
        self,
        sid: int,
        shard: Any,
        embeddings: np.ndarray,
        search_k: int,
        route,
        gpu_results: List[Optional[Tuple[np.ndarray, np.ndarray]]],
        gpu_ms_holder: List[float],
        gpu_ms_lock: threading.Lock,
    ) -> None:
        """Per-shard GPU search; matches upstream index_wrapper.py:409-415 gpu_worker."""
        t0 = time.perf_counter()
        with self._temporary_index_nprobe(shard, route.width):
            d, i = shard.search_preassigned(
                embeddings, search_k, route.centroids, route.distances,
            )
        gpu_results[sid] = (
            np.asarray(d, dtype=np.float32),
            np.asarray(i, dtype=np.int64),
        )
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        with gpu_ms_lock:
            gpu_ms_holder[0] += elapsed_ms

    # ---------- dispatcher (partial + final) ----------

    def _emit_partial(self, ids: np.ndarray, scores: np.ndarray) -> None:
        self._stats.dispatcher_partial_events += 1
        callback = self._config.dispatcher_callback
        if callback is None:
            return
        try:
            callback({
                "kind": "partial",
                "ids": np.asarray(ids, dtype=np.int64).tolist(),
                "scores": np.asarray(scores, dtype=np.float32).tolist(),
            })
        except Exception as exc:
            raise RuntimeError("vectorliterag dispatcher callback failed") from exc

    def _emit_final(self, ids: np.ndarray, scores: np.ndarray) -> None:
        self._stats.dispatcher_final_events += 1
        callback = self._config.dispatcher_callback
        if not self._config.dispatcher_enabled or callback is None:
            return
        try:
            callback({
                "kind": "final",
                "ids": np.asarray(ids, dtype=np.int64).tolist(),
                "scores": np.asarray(scores, dtype=np.float32).tolist(),
            })
        except Exception as exc:
            raise RuntimeError("vectorliterag dispatcher callback failed") from exc

    # ---------- SLO repartition trigger ----------

    def _maybe_trigger_repartition(self) -> None:
        """Spawn background repartition writer when SLO attainment below threshold.

        Only one trigger in flight at a time. The background thread writes a
        new .imap to disk; it takes effect on the next engine init.
        """
        if not self._slo_window.should_repartition():
            return
        output_path = self._config.repartition_output_path
        if not output_path:
            return  # persistence disabled
        with self._repartition_lock:
            if (
                self._repartition_in_flight is not None
                and self._repartition_in_flight.is_alive()
            ):
                return
            cluster_access = self._collect_cluster_access()
            nlist = int(getattr(self._engine.index, "nlist", 0))
            num_shards = max(1, len(list(self._engine._iter_gpu_ivf_shards())))
            if nlist <= 0:
                return
            self._stats.repartition_triggered_count += 1
            self._repartition_in_flight = trigger_repartition_async(
                cluster_access,
                nlist=nlist,
                num_shards=num_shards,
                output_path=output_path,
                gpu_fill_ratio=float(self._config.repartition_gpu_fill_ratio),
            )
            # Reset window so we don't re-trigger immediately
            self._slo_window.reset()

    def _collect_cluster_access(self) -> Dict[int, int]:
        get_stats = getattr(self._engine, "get_cluster_stats", None)
        if get_stats is None:
            return {}
        snapshot = get_stats()
        if not isinstance(snapshot, dict):
            return {}
        out: Dict[int, int] = {}
        for lid, values in snapshot.items():
            try:
                lid_int = int(lid)
            except (TypeError, ValueError):
                continue
            if lid_int < 0:
                continue
            if isinstance(values, dict):
                out[lid_int] = int(values.get("probe_count", 0))
            else:
                out[lid_int] = int(values)
        return out

    # ---------- residency snapshot ----------

    def _capture_residency_snapshot(self) -> None:
        collector = getattr(
            self._engine, "_vectorliterag_collect_residency_stats", None,
        )
        if collector is None:
            return
        snapshot = collector()
        if snapshot:
            self._stats.on_residency_snapshot(snapshot)

    # ---------- helpers ----------

    class _NprobeCtx:
        def __init__(self, index: Any, nprobe: int):
            self._index = index
            self._nprobe = int(nprobe)
            self._prev: Optional[int] = None

        def __enter__(self):
            if hasattr(self._index, "nprobe"):
                self._prev = int(self._index.nprobe)
                self._index.nprobe = self._nprobe
            return self

        def __exit__(self, *exc):
            if self._prev is not None and hasattr(self._index, "nprobe"):
                self._index.nprobe = self._prev

    def _temporary_index_nprobe(self, index: Any, nprobe: int):
        return LiteragSearchAdapter._NprobeCtx(index, nprobe)
