"""# VectorLiteRAG: numpy-vectorized (query, probe) → shard routing.

Functional equivalent of upstream `_ranks_and_group` (numba) at
`VectorLiteRAG-AE/index/index_wrapper.py:14-76`. We use numpy primitives to
avoid the numba dependency. Group every (query, probe) pair by its owning
shard (or CPU fallback when `list_to_shard[lid] == -1`) and produce per-shard
(nquery, max_per_query_in_shard) centroid + distance arrays.

Returns a RoutingPlan with:
  - shard_routes[sid] for sid in [0, shard_count): GPU shard routes
  - cpu_route: CPU fallback route (shard_id == -1)
plus aggregate stats (routed_probe_count, total_probe_slots, skipped_shard_count).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Sequence

import numpy as np


@dataclass
class _Route:
    """Per-target (one shard or CPU) routed centroids + distances.

    centroids: (nquery, max_per_query) int64 with -1 padding
    distances: (nquery, max_per_query) float32 with 0.0 padding
    nprobe_total: total # of valid (query, probe) pairs assigned to this target
    """

    centroids: np.ndarray
    distances: np.ndarray
    nprobe_total: int

    @property
    def width(self) -> int:
        return int(self.centroids.shape[1]) if self.centroids.ndim == 2 else 0


@dataclass
class RoutingPlan:
    shard_routes: Dict[int, _Route]   # sid -> Route (sid in [0, shard_count))
    cpu_route: _Route                  # shard_id == -1 fallback
    routed_probe_count: int            # # of (q, p) pairs routed to any GPU shard
    total_probe_slots: int             # nquery * total_nprobe (denominator)
    skipped_shard_count: int           # # of GPU shards with 0 routed probes


def route_queries_vectorized(
    assigned_centroids: np.ndarray,
    centroid_distances: np.ndarray,
    list_to_shard: Sequence[int],
    *,
    shard_count: int,
) -> RoutingPlan:
    """Vectorized routing: (nquery, total_nprobe) → per-shard + CPU buckets.

    Args:
        assigned_centroids: (nquery, total_nprobe) int64 — quantizer output.
            -1 entries are treated as padding and routed nowhere.
        centroid_distances: (nquery, total_nprobe) float32 — matching distances.
        list_to_shard: per-cluster shard owner array (length nlist). -1 = CPU.
        shard_count: number of GPU shards (>= 0).

    Returns:
        RoutingPlan with per-shard and CPU fallback Route objects.

    Algorithm:
        1. Flatten to (nquery * total_nprobe,) arrays of (qid, lid, dist).
        2. Mask out -1 lids.
        3. For each lid, look up shard_id via np.take(list_to_shard, lid).
           Out-of-range lids fall to CPU.
        4. For each target sid in {0..shard_count-1, -1}:
           - mask = flat_shard == sid
           - sel_qid, sel_lid, sel_dist = arrays under mask
           - per-query count via np.bincount → max_width
           - Stable-argsort sel_qid to group by query, then derive col index
             via cumulative offset → scatter into (nquery, max_width) output.
    """
    if assigned_centroids.ndim != 2:
        raise ValueError("assigned_centroids must be 2D (nquery, total_nprobe)")
    if centroid_distances.shape != assigned_centroids.shape:
        raise ValueError("assigned_centroids and centroid_distances shape mismatch")
    if shard_count < 0:
        raise ValueError("shard_count must be >= 0")

    nquery, total_nprobe = assigned_centroids.shape
    total_slots = int(nquery * total_nprobe)
    list_to_shard_arr = np.asarray(list_to_shard, dtype=np.int64)
    nlist = int(list_to_shard_arr.shape[0])

    flat_lid = assigned_centroids.reshape(-1).astype(np.int64, copy=False)
    flat_dist = centroid_distances.reshape(-1).astype(np.float32, copy=False)
    flat_qid = np.repeat(
        np.arange(nquery, dtype=np.int64), total_nprobe
    )

    # Compute per-pair shard target. Sentinel:
    #   -2 = invalid (padding lid < 0; do not route anywhere)
    #   -1 = CPU fallback (lid out of range OR list_to_shard[lid] == -1)
    #   0..shard_count-1 = GPU shard
    flat_shard = np.full_like(flat_lid, -2, dtype=np.int64)
    in_range = (flat_lid >= 0) & (flat_lid < nlist)
    flat_shard[in_range] = list_to_shard_arr[flat_lid[in_range]]
    # Lids >= nlist treated as CPU fallback (defensive)
    over_range = (flat_lid >= 0) & (flat_lid >= nlist)
    if nlist == 0:
        # No shard table → everything is CPU fallback
        cpu_mask_extra = flat_lid >= 0
        flat_shard[cpu_mask_extra] = -1
    else:
        flat_shard[over_range] = -1

    routed_probe_count = 0
    shard_routes: Dict[int, _Route] = {}
    skipped_shard_count = 0

    targets = list(range(shard_count)) + [-1]
    for tgt in targets:
        route = _build_route_for_target(
            flat_shard, flat_qid, flat_lid, flat_dist, tgt, nquery,
        )
        if tgt >= 0:
            shard_routes[int(tgt)] = route
            if route.nprobe_total > 0:
                routed_probe_count += route.nprobe_total
            else:
                skipped_shard_count += 1
        else:
            cpu_route = route

    return RoutingPlan(
        shard_routes=shard_routes,
        cpu_route=cpu_route,
        routed_probe_count=int(routed_probe_count),
        total_probe_slots=int(total_slots),
        skipped_shard_count=int(skipped_shard_count),
    )


def _build_route_for_target(
    flat_shard: np.ndarray,
    flat_qid: np.ndarray,
    flat_lid: np.ndarray,
    flat_dist: np.ndarray,
    target: int,
    nquery: int,
) -> _Route:
    mask = flat_shard == target
    if not bool(mask.any()):
        return _Route(
            centroids=np.full((nquery, 0), -1, dtype=np.int64),
            distances=np.zeros((nquery, 0), dtype=np.float32),
            nprobe_total=0,
        )

    sel_qid = flat_qid[mask]
    sel_lid = flat_lid[mask]
    sel_dist = flat_dist[mask]

    per_q = np.bincount(sel_qid, minlength=nquery).astype(np.int64, copy=False)
    max_w = int(per_q.max()) if nquery else 0
    if max_w == 0:
        return _Route(
            centroids=np.full((nquery, 0), -1, dtype=np.int64),
            distances=np.zeros((nquery, 0), dtype=np.float32),
            nprobe_total=int(per_q.sum()),
        )

    # Stable-argsort by qid → group elements of same qid contiguously
    order = np.argsort(sel_qid, kind="stable")
    sorted_qid = sel_qid[order]
    sorted_lid = sel_lid[order]
    sorted_dist = sel_dist[order]

    # For each element at index i (in sorted array), its column position within
    # the qid block is: i - start_offset_of(sorted_qid[i]).
    # start_offsets = cumulative sum of per_q shifted right by 1.
    start_offsets = np.empty(nquery, dtype=np.int64)
    start_offsets[0] = 0
    np.cumsum(per_q[:-1], out=start_offsets[1:])
    col = np.arange(sorted_qid.shape[0], dtype=np.int64) - start_offsets[sorted_qid]

    out_lid = np.full((nquery, max_w), -1, dtype=np.int64)
    out_dist = np.zeros((nquery, max_w), dtype=np.float32)
    out_lid[sorted_qid, col] = sorted_lid
    out_dist[sorted_qid, col] = sorted_dist

    return _Route(
        centroids=out_lid,
        distances=out_dist,
        nprobe_total=int(sel_qid.shape[0]),
    )


def merge_and_rerank(
    cpu_d: np.ndarray | None,
    cpu_i: np.ndarray | None,
    gpu_results: Sequence[tuple | None],
    k: int,
    *,
    keep_max: bool,
) -> tuple:
    """Merge top-k from CPU + per-shard GPU results into one (nquery, k).

    Mirrors upstream `merge_and_rerank` (index_wrapper.py:351-380): concatenate
    per-source top-k arrays per query, then take the global top-k.

    Args:
        cpu_d: (nquery, k_cpu) float32 or None when CPU empty
        cpu_i: (nquery, k_cpu) int64 or None
        gpu_results: list of (D, I) tuples per GPU shard, with None for skipped
        k: target top-k width
        keep_max: True for similarity (higher better)

    Returns:
        (final_d, final_i): (nquery, k) float32 / int64
    """
    streams_d = []
    streams_i = []
    if cpu_d is not None and cpu_i is not None and cpu_d.shape[1] > 0:
        streams_d.append(np.asarray(cpu_d, dtype=np.float32))
        streams_i.append(np.asarray(cpu_i, dtype=np.int64))
    nquery = None
    for r in gpu_results:
        if r is None:
            continue
        d, i = r
        if d is None or i is None or d.shape[1] == 0:
            continue
        streams_d.append(np.asarray(d, dtype=np.float32))
        streams_i.append(np.asarray(i, dtype=np.int64))
        nquery = int(d.shape[0])

    if nquery is None and streams_d:
        nquery = int(streams_d[0].shape[0])
    if nquery is None:
        # no CPU, no GPU result — caller error
        raise RuntimeError("merge_and_rerank: no results to merge")

    if not streams_d:
        sentinel = -np.inf if keep_max else np.inf
        return (
            np.full((nquery, k), sentinel, dtype=np.float32),
            np.full((nquery, k), -1, dtype=np.int64),
        )

    combined_d = np.concatenate(streams_d, axis=1)
    combined_i = np.concatenate(streams_i, axis=1)
    if keep_max:
        order = np.argsort(-combined_d, axis=1, kind="stable")[:, :k]
    else:
        order = np.argsort(combined_d, axis=1, kind="stable")[:, :k]
    rows = np.arange(nquery)[:, None]
    return combined_d[rows, order], combined_i[rows, order]
