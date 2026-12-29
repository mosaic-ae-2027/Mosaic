"""# HedraRAG: faithful upstream adapter (refactored 2026-05-09 — Part A multi-GPU fan-out).

Pipeline:
  embeddings → quantizer.search(total_nprobe) → assigned_centroids
   ↓ history-based reorder (hit_cluster > old_assigned > others)
   ↓ stage loop (uniform nprobe_minibatch; external heap continuation):
       - compute effective_list_to_shard = static_list_to_shard ⋂ gpu_resident_lists
       - route (query, probe) pairs → per-shard + CPU buckets via
         literag.routing.route_queries_vectorized
       - per shard: threading.Thread(shard.search_preassigned(...))
       - CPU fallback: engine._cpu_index.search_preassigned(...)
       - join shards → merge all bucket outputs via merge_topk_streams
       - stage≥1: merge with previous global_scores/global_ids (heap continuation)
   ↓ filler-style speculation (when nquery < spec_total_size)
   ↓ dispatcher_callback("final", payload={ids, scores, is_spec})

Removed (vs 2026-05-02):
  - `search_preassigned_heterag_nprobe` dependency (not on GpuIndexIVFFlat; see
    INV-HET-MG-2). Heap continuation moved to Python via `merge_topk_streams`.
  - `_flatten_uniform`: unneeded — standard `search_preassigned` accepts 2D Iq/Dq
    directly and skips -1 keys internally (IndexIVF.cpp:515, "not enough
    centroids for multiprobe"). INV-HET-MG-4.
  - `split_centroids_by_residency`: unified with shard split into a single
    effective_list_to_shard + `route_queries_vectorized` call. INV-HET-MG-3.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from ..literag.routing import route_queries_vectorized
from ..utils import load_docs
from .cpu_gpu_split import gpu_resident_lists, merge_topk_streams
from .filler_speculation import mark_is_spec, select_filler_queries
from .reorder import reorder_assigned_clusters
from .types import HeteragBatchStats, HeteragConfig, HeteragHistoryEntry


class HeteragSearchAdapter:
    """# HedraRAG: faithful upstream-equivalent staged IVF search."""

    def __init__(self, engine: Any, config: HeteragConfig):
        self._engine = engine
        self._config = config
        self._history: "OrderedDict[str, HeteragHistoryEntry]" = OrderedDict()
        self._stats = HeteragBatchStats()
        self._keep_max = bool(
            faiss.is_similarity_metric(
                getattr(engine.index, "metric_type", faiss.METRIC_L2)
            )
        )
        # INV-HET-MG-3: resolve shard fan-out topology once at adapter init.
        # Engine rebuilds this adapter per reinit, so it's always fresh.
        self._shards = self._resolve_shards()
        self._static_list_to_shard = self._resolve_static_list_to_shard()
        self._cpu_index = getattr(engine, "_cpu_index", None)

    # ---------- fan-out topology resolution ----------

    def _resolve_shards(self) -> List[Any]:
        """INV-HET-MG-3: list of per-GPU IVF shards.

        - Multi-GPU (IndexShardsIVF): returns the concrete GpuIndexIVFFlat
          shards via `engine._iter_gpu_ivf_shards()`.
        - Single-GPU (GpuIndexIVFFlat) OR CPU-only (IndexIVFFlat): returns
          `[engine.index]` when it exposes `search_preassigned`, else `[]`.
        """
        shards = list(self._engine._iter_gpu_ivf_shards())
        if shards:
            return shards
        idx = getattr(self._engine, "index", None)
        if idx is not None and hasattr(idx, "search_preassigned"):
            return [idx]
        return []

    def _resolve_static_list_to_shard(self) -> np.ndarray:
        """INV-HET-MG-3: nlist-sized int64 map of lid→shard_owner.

        - Multi-GPU: copy `engine._list_to_shard` (populated by
          build_sharded_ivfflat_cpu_offload_index; -1 = CPU fallback).
        - Single-GPU (1 shard): all lids owned by shard 0.
        - CPU-only: all lids -1 (route everything to CPU).
        """
        nlist = int(getattr(self._engine.index, "nlist", 0))
        if nlist <= 0:
            return np.zeros((0,), dtype=np.int64)
        engine_map = getattr(self._engine, "_list_to_shard", None) or []
        if engine_map and len(engine_map) == nlist:
            return np.asarray(engine_map, dtype=np.int64)
        if len(self._shards) >= 1:
            return np.zeros((nlist,), dtype=np.int64)
        return np.full((nlist,), -1, dtype=np.int64)

    def _effective_list_to_shard(self, nlist: int) -> np.ndarray:
        """INV-HET-MG-3: apply runtime residency filter to the static map.

        For every lid whose `list_to_shard[lid] >= 0` but NOT currently on
        GPU (per `faiss.get_evicted_lists`), override to -1 so it routes to
        CPU fallback. When `cpu_gpu_split_enabled=False` we treat everything
        as resident (INV-HET-MG-10).
        """
        if self._config.cpu_gpu_split_enabled:
            gpu_set = gpu_resident_lists(self._engine.index, nlist)
        else:
            gpu_set = frozenset(range(nlist))

        effective = self._static_list_to_shard.copy()
        if effective.size == 0:
            return effective
        if not gpu_set:
            # Fully evicted — route everything with a known shard owner to CPU.
            effective[effective >= 0] = -1
            return effective

        resident_mask = np.zeros(effective.shape[0], dtype=bool)
        # Bulk index assignment; gpu_set is a frozenset[int] of lids.
        gpu_arr = np.fromiter(gpu_set, dtype=np.int64, count=len(gpu_set))
        # Guard against stray out-of-range lids in gpu_set.
        gpu_arr = gpu_arr[(gpu_arr >= 0) & (gpu_arr < effective.shape[0])]
        resident_mask[gpu_arr] = True
        effective[~resident_mask] = -1
        return effective

    # ---------- public entry (unchanged shape vs 2026-05-02) ----------

    def get_stats(self) -> dict:
        stats = self._stats.as_dict()
        stats["history_size"] = len(self._history)
        return stats

    def search_preencoded(
        self,
        embeddings: np.ndarray,
        query_texts: Sequence[str],
        query_id_list: Optional[Sequence[Any]],
        num: int,
        return_score: bool,
    ):
        total_nprobe = int(getattr(self._engine.config, "nprobe", 0))
        self._config.validate(total_nprobe)
        stage_size = self._config.resolved_stage_size(total_nprobe)
        search_k = max(int(num), int(getattr(self._engine, "larger_topk", num)))
        nquery = int(embeddings.shape[0])

        # 1) Quantize → assigned centroids (per upstream hete_engine_spec.py:200)
        centroid_distances, assigned_centroids = self._engine.index.quantizer.search(
            embeddings, total_nprobe
        )

        # 2) Per-query history reorder (per upstream hete_engine_spec.py:209-220)
        prepared_centroids: List[np.ndarray] = []
        prepared_distances: List[np.ndarray] = []
        history_keys: List[str] = []
        contributing_clusters: List[List[int]] = [[] for _ in range(nquery)]
        reordered_queries = 0

        for idx in range(nquery):
            query_text = query_texts[idx] if idx < len(query_texts) else ""
            request = (
                query_id_list[idx]
                if query_id_list and idx < len(query_id_list)
                else None
            )
            history_key = self._resolve_history_key(query_text, request)
            history_keys.append(history_key)
            history = self._history.get(history_key)
            reordered_centroids, reordered_distances, reordered = reorder_assigned_clusters(
                assigned_centroids[idx],
                centroid_distances[idx],
                history if self._config.reorder_enabled else None,
            )
            if reordered:
                reordered_queries += 1
            prepared_centroids.append(reordered_centroids)
            prepared_distances.append(reordered_distances)

        # 3) Stage loop with uniform minibatch + external heap continuation
        global_scores = self._initial_scores(nquery, search_k)
        global_ids = np.full((nquery, search_k), -1, dtype=np.int64)

        nlist_attr = int(getattr(self._engine.index, "nlist", 0))

        for stage_index, start in enumerate(range(0, total_nprobe, stage_size)):
            stop = min(start + stage_size, total_nprobe)
            stage_centroids = np.asarray(
                [row[start:stop] for row in prepared_centroids],
                dtype=np.int64,
            )
            stage_distances = np.asarray(
                [row[start:stop] for row in prepared_distances],
                dtype=np.float32,
            )

            prev_top_ids = global_ids[:, :num].copy()

            global_scores, global_ids = self._search_stage(
                embeddings=embeddings,
                stage_centroids=stage_centroids,
                stage_distances=stage_distances,
                global_scores=global_scores,
                global_ids=global_ids,
                search_k=search_k,
                init_heap=(stage_index == 0),
                nlist=nlist_attr,
            )

            # Track contributing clusters (per upstream hit_cluster logic)
            for row_idx in range(nquery):
                if not np.array_equal(prev_top_ids[row_idx], global_ids[row_idx, :num]):
                    _extend_unique(
                        contributing_clusters[row_idx],
                        stage_centroids[row_idx].tolist(),
                    )

            self._stats.stage_searches += 1

        self._stats.batches += 1
        self._stats.reordered_queries += reordered_queries

        # 4) Finalize results
        final_ids = np.asarray(global_ids[:, :num], dtype=np.int64)
        final_scores = np.asarray(global_scores[:, :num], dtype=np.float32)
        flat_ids = final_ids.reshape(-1)
        batch_results = load_docs(self._engine.corpus, flat_ids)
        batch_results = [batch_results[i * num: (i + 1) * num] for i in range(nquery)]

        # 5) History update
        for idx in range(nquery):
            self._update_history(
                history_key=history_keys[idx],
                assigned_clusters=prepared_centroids[idx],
                contributing_clusters=contributing_clusters[idx],
            )

        # 6) Filler-style speculation (per upstream hete_engine_spec.py:325-347)
        filler_indices = select_filler_queries(
            final_ids,
            final_scores,
            spec_total_size=int(self._config.spec_total_size),
            keep_max=self._keep_max,
        )
        is_spec = mark_is_spec(nquery, filler_indices)
        self._stats.filler_emitted += int(is_spec.sum())

        # 7) Dispatcher: only "final" event with is_spec
        self._emit_final(final_ids, final_scores, is_spec)

        if return_score:
            return batch_results, final_scores.tolist()
        return batch_results

    # ---------- stage execution (Part A fan-out) ----------

    def _search_stage(
        self,
        *,
        embeddings: np.ndarray,
        stage_centroids: np.ndarray,
        stage_distances: np.ndarray,
        global_scores: np.ndarray,
        global_ids: np.ndarray,
        search_k: int,
        init_heap: bool,
        nlist: int,
    ):
        """Run one stage: unified routing + per-shard / CPU fan-out + merge.

        Steps (INV-HET-MG-3/4/5/7/8):
          a) effective_list_to_shard = static ∩ resident (or all-resident when
             cpu_gpu_split_enabled=False, INV-HET-MG-10).
          b) route_queries_vectorized → per-shard routes + CPU route.
          c) Threaded per-shard `search_preassigned` + main-thread CPU search.
          d) Join + merge all bucket outputs via `merge_topk_streams`.
          e) `init_heap=True` → direct replace; else merge with previous global.
        """
        # (a) residency × shard routing table
        effective = self._effective_list_to_shard(nlist)

        # (b) route
        shard_count = len(self._shards)
        plan = route_queries_vectorized(
            stage_centroids.astype(np.int64, copy=False),
            stage_distances.astype(np.float32, copy=False),
            list_to_shard=effective,
            shard_count=shard_count,
        )

        # Stats: per-stage routed counts (coherent with legacy cpu_split/gpu_split)
        gpu_probes = int(plan.routed_probe_count)
        cpu_probes = int(plan.cpu_route.nprobe_total)
        self._stats.gpu_split_lists += gpu_probes
        self._stats.cpu_split_lists += cpu_probes

        # (c) launch shard workers + CPU main-thread search
        shard_outputs: List[Optional[Tuple[np.ndarray, np.ndarray]]] = (
            [None] * shard_count
        )
        shard_errors: List[Optional[BaseException]] = [None] * shard_count
        threads: List[threading.Thread] = []
        for sid in range(shard_count):
            route = plan.shard_routes.get(sid)
            if route is None or route.width == 0:
                continue
            shard = self._shards[sid]
            t = threading.Thread(
                target=self._search_one_shard,
                args=(sid, shard, embeddings, search_k, route, shard_outputs, shard_errors),
                name=f"heterag-shard-{sid}",
                daemon=False,
            )
            t.start()
            threads.append(t)

        cpu_out: Optional[Tuple[np.ndarray, np.ndarray]] = None
        if plan.cpu_route.width > 0 and self._cpu_index is not None \
                and hasattr(self._cpu_index, "search_preassigned"):
            # `replacement_search_preassigned` asserts Iq.shape == (n, self.nprobe);
            # per-stage cpu_route width != index.nprobe, so temporarily rewire.
            with _NprobeCtx(self._cpu_index, plan.cpu_route.width):
                cs, ci = self._cpu_index.search_preassigned(
                    embeddings,
                    search_k,
                    plan.cpu_route.centroids,
                    plan.cpu_route.distances,
                )
            cpu_out = (
                np.asarray(cs, dtype=np.float32),
                np.asarray(ci, dtype=np.int64),
            )

        for t in threads:
            t.join()
        for err in shard_errors:
            if err is not None:
                raise err

        # (d) merge all bucket outputs into stage-level top-k
        stage_scores: Optional[np.ndarray] = None
        stage_ids: Optional[np.ndarray] = None
        for out in [cpu_out] + shard_outputs:
            if out is None:
                continue
            if stage_scores is None:
                stage_scores, stage_ids = out[0], out[1]
                continue
            stage_scores, stage_ids = merge_topk_streams(
                stage_scores, stage_ids, out[0], out[1],
                search_k, keep_max=self._keep_max,
            )

        if stage_scores is None:
            # Empty stage (all rows had zero valid centroids) — pass through.
            return global_scores, global_ids

        # (e) external heap continuation across stages
        if init_heap:
            return stage_scores, stage_ids
        return merge_topk_streams(
            global_scores, global_ids, stage_scores, stage_ids,
            search_k, keep_max=self._keep_max,
        )

    @staticmethod
    def _search_one_shard(
        sid: int,
        shard: Any,
        embeddings: np.ndarray,
        search_k: int,
        route: Any,
        out_buf: List[Optional[Tuple[np.ndarray, np.ndarray]]],
        err_buf: Optional[List[Optional[BaseException]]] = None,
    ) -> None:
        """Per-shard `search_preassigned`. -1-padded keys are safe
        (IndexIVF.cpp:515 skips them). INV-HET-MG-4/8.

        The Python wrapper `replacement_search_preassigned` asserts
        Iq.shape == (n, self.nprobe); per-stage per-shard width ≠
        index.nprobe, so we temporarily rebind the shard's nprobe via
        `_NprobeCtx` (same pattern as literag/adapter.py gpu_worker).
        """
        try:
            with _NprobeCtx(shard, int(route.width)):
                ds, ids = shard.search_preassigned(
                    embeddings, search_k, route.centroids, route.distances,
                )
            out_buf[sid] = (
                np.asarray(ds, dtype=np.float32),
                np.asarray(ids, dtype=np.int64),
            )
        except BaseException as exc:
            if err_buf is not None:
                err_buf[sid] = exc
            else:
                raise

    # ---------- history (flat qid, upstream-faithful) ----------

    def _resolve_history_key(self, query_text: str, request: Optional[Any]) -> str:
        """Flat qid history key (per upstream hete_engine_spec.py:207)."""
        if request is not None:
            taskid = getattr(request, "taskid", None)
            if taskid is not None:
                tid = getattr(taskid, "id", None)
                if tid is not None:
                    return f"qid:{tid}"
            rid = getattr(request, "id", None)
            if rid is not None:
                return f"qid:{rid}"
            sid = (
                request.get("session_id")
                if isinstance(request, dict)
                else getattr(request, "session_id", None)
            )
            if sid:
                return f"sid:{sid}"
        query = str(query_text or "").strip()
        if not query:
            return "query:<empty>"
        return f"query:{query}"

    def _update_history(
        self,
        history_key: str,
        assigned_clusters: np.ndarray,
        contributing_clusters: Sequence[int],
    ) -> None:
        self._history[history_key] = HeteragHistoryEntry(
            assigned_clusters=tuple(int(x) for x in assigned_clusters.tolist()),
            contributing_clusters=tuple(int(x) for x in contributing_clusters),
        )
        self._history.move_to_end(history_key)
        while len(self._history) > self._config.history_max_entries:
            self._history.popitem(last=False)

    # ---------- dispatcher (single "final" event) ----------

    def _emit_final(
        self,
        final_ids: np.ndarray,
        final_scores: np.ndarray,
        is_spec: np.ndarray,
    ) -> None:
        self._stats.dispatcher_final_events += 1
        callback = self._config.dispatcher_callback
        if callback is None:
            return
        event = {
            "kind": "final",
            "ids": final_ids.tolist(),
            "scores": final_scores.tolist(),
            "is_spec": is_spec.tolist(),
        }
        try:
            callback(event)
        except Exception as exc:
            raise RuntimeError("heterag_dispatcher_callback failed") from exc

    # ---------- helpers ----------

    def _initial_scores(self, nquery: int, k: int) -> np.ndarray:
        if self._keep_max:
            return np.full((nquery, k), -np.inf, dtype=np.float32)
        return np.full((nquery, k), np.inf, dtype=np.float32)


def _extend_unique(target: List[int], values: Iterable[int]) -> None:
    existing = set(int(x) for x in target)
    for value in values:
        value = int(value)
        if value < 0 or value in existing:
            continue
        target.append(value)
        existing.add(value)


class _NprobeCtx:
    """Temporarily rebind `index.nprobe` for a per-stage / per-shard width.

    The faiss Python wrapper `replacement_search_preassigned`
    ([class_wrappers.py](../class_wrappers.py)) asserts that
    `Iq.shape == (n, self.nprobe)`. Our adapter routes a variable-width
    subset of centroids to each shard / CPU bucket, so we must rebind
    nprobe to the bucket width for the duration of the call. Mirrors
    `literag.adapter._NprobeCtx` one-for-one.
    """

    __slots__ = ("_index", "_nprobe", "_prev")

    def __init__(self, index: Any, nprobe: int) -> None:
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
