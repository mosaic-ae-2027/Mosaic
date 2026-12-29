# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""# NOTE: InfUMA-integrated scheduling adapter for IVF search.

This adapter implements the "ours" strategy, which combines:
1. Staged nprobe search (similar to HedraRAG)
2. History-based cluster reordering (reuse from heterag)
3. Real-time serving stats update via InfUMA ServingInfo SHM

Multi-GPU note (mosaic-ae 2026-05-09): when ``engine.index`` is
``IndexShardsIVF`` (no top-level ``search_preassigned``), the stage search
fans out per-shard via ``route_queries_vectorized`` + ``merge_topk_streams``,
mirroring heterag's pattern. The ``_NprobeCtx`` helper rebinds
``index.nprobe`` to match each per-shard slice width to satisfy the
``replacement_search_preassigned`` shape assertion in class_wrappers.py.
"""

from __future__ import annotations

import threading
from collections import OrderedDict
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import faiss
import numpy as np

from ..utils import load_docs
from ..heterag.reorder import reorder_assigned_clusters
from ..heterag.cpu_gpu_split import merge_topk_streams
from ..literag.routing import route_queries_vectorized
from .types import OursBatchStats, OursConfig, OursHistoryEntry


class _NprobeCtx:
    """Temporarily rebind ``index.nprobe`` for a stage / per-shard slice
    width so ``replacement_search_preassigned``'s
    ``Iq.shape == (n, self.nprobe)`` assertion holds. Same pattern as
    ``heterag.adapter._NprobeCtx`` and ``literag.adapter._NprobeCtx``.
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


class OursSearchAdapter:
    """# NOTE: InfUMA-integrated scheduling adapter."""

    def __init__(self, engine: Any, config: OursConfig):
        self._engine = engine
        self._config = config
        self._history: OrderedDict[str, OursHistoryEntry] = OrderedDict()
        self._stats = OursBatchStats()
        self._keep_max = bool(
            faiss.is_similarity_metric(
                getattr(engine.index, "metric_type", faiss.METRIC_L2)
            )
        )

        # Validate engine requirements
        if not hasattr(engine.index, "quantizer"):
            raise RuntimeError(
                "ours strategy requires an IVF index exposing quantizer"
            )

        # Resolve multi-GPU vs single-GPU/CPU dispatch path. Multi-GPU
        # IndexShardsIVF lacks top-level search_preassigned; we fan out
        # per-shard via route_queries_vectorized.
        self._shards: List[Any] = list(
            getattr(engine, "_iter_gpu_ivf_shards", lambda: [])()
        )
        self._is_multi_gpu = (
            not hasattr(engine.index, "search_preassigned")
            and len(self._shards) > 0
        )
        if self._is_multi_gpu:
            engine_map = getattr(engine, "_list_to_shard", None)
            if engine_map is None or len(engine_map) == 0:
                raise RuntimeError(
                    "ours multi-GPU dispatch requires engine._list_to_shard "
                    "(populated by sharded cpu_offload init path)"
                )
            self._list_to_shard = list(engine_map)
        else:
            self._list_to_shard = []
            if not hasattr(engine.index, "search_preassigned"):
                raise RuntimeError(
                    "ours strategy requires either index.search_preassigned "
                    "(single-GPU) or _iter_gpu_ivf_shards() shards (multi-GPU)"
                )

    def _current_list_to_shard(self) -> np.ndarray:
        mapping = getattr(self._engine, "_list_to_shard", None)
        if mapping is None or len(mapping) == 0:
            mapping = self._list_to_shard
        if mapping is None or len(mapping) == 0:
            raise RuntimeError("ours multi-GPU dispatch lost list_to_shard map")
        return np.asarray(mapping, dtype=np.int64)

    def get_stats(self) -> Dict[str, Any]:
        """Return adapter stats for audits and ablations."""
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
        """Staged search with InfUMA coordination."""
        total_nprobe = int(getattr(self._engine.config, "nprobe", 0))
        self._config.validate(total_nprobe)
        stage_size = self._config.resolved_stage_size(total_nprobe)
        search_k = max(int(num), int(getattr(self._engine, "larger_topk", num)))
        nquery = int(embeddings.shape[0])

        # 1. Quantizer search for centroid assignment
        centroid_distances, assigned_centroids = self._engine.index.quantizer.search(
            embeddings, total_nprobe
        )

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

            # Reorder clusters using history (reuse heterag module)
            reordered_centroids, reordered_distances, reordered = reorder_assigned_clusters(
                assigned_centroids[idx],
                centroid_distances[idx],
                history if self._config.reorder_enabled else None,
            )
            if reordered:
                reordered_queries += 1
            prepared_centroids.append(reordered_centroids)
            prepared_distances.append(reordered_distances)

        # 2. Staged search
        global_scores = self._initial_scores(nquery, search_k)
        global_ids = np.full((nquery, search_k), -1, dtype=np.int64)
        total_stages = (total_nprobe + stage_size - 1) // stage_size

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

            # Stage search
            prev_top_ids = global_ids[:, :num].copy()
            global_scores, global_ids = self._stage_dispatch(
                embeddings, stage_centroids, stage_distances,
                global_scores, global_ids, search_k,
                init_heap=(stage_index == 0),
            )

            # Track contributing clusters
            for row_idx in range(nquery):
                if not np.array_equal(prev_top_ids[row_idx], global_ids[row_idx, :num]):
                    _extend_unique(
                        contributing_clusters[row_idx],
                        stage_centroids[row_idx].tolist(),
                    )

            self._stats.stage_searches += 1

        self._stats.batches += 1
        self._stats.reordered_queries += reordered_queries

        # 4. Finalize results
        final_ids = np.asarray(global_ids[:, :num], dtype=np.int64)
        final_scores = np.asarray(global_scores[:, :num], dtype=np.float32)
        flat_ids = final_ids.reshape(-1)
        batch_results = load_docs(self._engine.corpus, flat_ids)
        batch_results = [batch_results[i * num: (i + 1) * num] for i in range(nquery)]

        # 5. Update history and serving stats
        for idx in range(nquery):
            self._update_history(
                history_key=history_keys[idx],
                assigned_clusters=prepared_centroids[idx],
                contributing_clusters=contributing_clusters[idx],
            )

        # 6. Optional dispatcher callback
        if self._config.dispatcher_callback is not None:
            try:
                self._config.dispatcher_callback({
                    "kind": "final",
                    "stage_index": total_stages,
                    "total_stages": total_stages,
                    "ids": final_ids.tolist(),
                    "scores": final_scores.tolist(),
                })
            except Exception as exc:
                raise RuntimeError("ours dispatcher callback failed") from exc

        if return_score:
            return batch_results, final_scores.tolist()
        return batch_results

    def _stage_dispatch(
        self,
        embeddings: np.ndarray,
        stage_centroids: np.ndarray,
        stage_distances: np.ndarray,
        global_scores: np.ndarray,
        global_ids: np.ndarray,
        search_k: int,
        init_heap: bool,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Stage-level dispatch: single-GPU direct search, or multi-GPU
        per-shard fan-out + external top-k merge. Mirrors heterag adapter.

        Single-GPU/CPU: ``self._engine.index.search_preassigned`` with C++
        heap continuation via D=, I=.

        Multi-GPU: route stage's (query, probe) pairs to owning shard via
        ``route_queries_vectorized`` (using ``engine._list_to_shard``);
        fan out shard.search_preassigned in parallel threads with
        ``_NprobeCtx`` rebinding nprobe; merge per-shard top-k via
        ``merge_topk_streams``; stage continuation also done in Python.
        """
        if not self._is_multi_gpu:
            width = int(stage_centroids.shape[1])
            with _NprobeCtx(self._engine.index, width):
                return self._engine.index.search_preassigned(
                    embeddings,
                    search_k,
                    stage_centroids,
                    stage_distances,
                    D=global_scores,
                    I=global_ids,
                )

        plan = route_queries_vectorized(
            stage_centroids,
            stage_distances,
            list_to_shard=self._current_list_to_shard(),
            shard_count=len(self._shards),
        )

        shard_outs: List[Optional[Tuple[np.ndarray, np.ndarray]]] = (
            [None] * len(self._shards)
        )
        threads: List[threading.Thread] = []
        active_sids: List[int] = []
        errors: List[Tuple[int, BaseException]] = []
        error_lock = threading.Lock()

        def _worker(sid: int, shard: Any, route: Any) -> None:
            try:
                with _NprobeCtx(shard, int(route.width)):
                    ds, ids = shard.search_preassigned(
                        embeddings, search_k, route.centroids, route.distances,
                    )
                shard_outs[sid] = (
                    np.asarray(ds, dtype=np.float32),
                    np.asarray(ids, dtype=np.int64),
                )
            except BaseException as exc:
                with error_lock:
                    errors.append((sid, exc))

        for sid, shard in enumerate(self._shards):
            route = plan.shard_routes.get(sid)
            if route is None or route.width == 0:
                continue
            active_sids.append(sid)
            t = threading.Thread(
                target=_worker, args=(sid, shard, route),
                name=f"ours-shard-{sid}", daemon=False,
            )
            t.start()
            threads.append(t)
        for t in threads:
            t.join()
        if errors:
            sid, exc = errors[0]
            raise RuntimeError(
                f"ours shard {sid} search_preassigned failed "
                f"({len(errors)} shard error(s))"
            ) from exc
        for sid in active_sids:
            if shard_outs[sid] is None:
                raise RuntimeError(
                    f"ours shard {sid} produced no result without an exception"
                )

        stage_scores: Optional[np.ndarray] = None
        stage_ids: Optional[np.ndarray] = None
        for out in shard_outs:
            if out is None:
                continue
            if stage_scores is None:
                stage_scores, stage_ids = out
            else:
                stage_scores, stage_ids = merge_topk_streams(
                    stage_scores, stage_ids, out[0], out[1],
                    search_k, keep_max=self._keep_max,
                )

        if stage_scores is None:
            return global_scores, global_ids
        if init_heap:
            return stage_scores, stage_ids
        return merge_topk_streams(
            global_scores, global_ids, stage_scores, stage_ids,
            search_k, keep_max=self._keep_max,
        )

    def _update_history(
        self,
        history_key: str,
        assigned_clusters: np.ndarray,
        contributing_clusters: Sequence[int],
    ) -> None:
        """Update query history for stable reordering."""
        self._history[history_key] = OursHistoryEntry(
            assigned_clusters=tuple(int(x) for x in assigned_clusters.tolist()),
            contributing_clusters=tuple(int(x) for x in contributing_clusters),
        )
        self._history.move_to_end(history_key)
        while len(self._history) > self._config.history_max_entries:
            self._history.popitem(last=False)
        self._stats.history_updates += 1

    def _resolve_history_key(self, query_text: str, request: Optional[Any]) -> str:
        """Generate a unique key for query history tracking."""
        if request is not None:
            # Prefer explicit session_id if present
            if hasattr(request, "session_id") and request.session_id is not None:
                return f"session:{request.session_id}"
            if hasattr(request, "id"):
                return f"request:{getattr(request, 'id')}"
            taskid = getattr(request, "taskid", None)
            if taskid is not None and hasattr(taskid, "id"):
                return f"task:{getattr(taskid, 'id')}"
        return f"query:{query_text}"

    def _initial_scores(self, nquery: int, k: int) -> np.ndarray:
        """Initialize score array based on metric type."""
        if self._keep_max:
            return np.full((nquery, k), -np.inf, dtype=np.float32)
        return np.full((nquery, k), np.inf, dtype=np.float32)


def _extend_unique(target: List[int], values: Iterable[int]) -> None:
    """Extend target list with unique values only."""
    existing = set(int(x) for x in target)
    for value in values:
        value = int(value)
        if value < 0 or value in existing:
            continue
        target.append(value)
        existing.add(value)

