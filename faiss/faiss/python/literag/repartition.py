"""# VectorLiteRAG: SLO attainment monitoring + background repartition trigger.

Mirrors `VectorLiteRAG-AE/index/index_wrapper.py:558-566` `_update_counters` +
`448-453` repartition trigger:
  - Track per-batch latency in a sliding window of size `REFRESH_INTERVAL=1000`
  - When average SLO attainment (mean of `latency_ms <= target_ms`) drops
    below `slo_attainment_threshold (0.9)`, spawn a background thread that
    rebuilds the cluster→shard map using current cluster_access counts and
    persists a new .imap to disk. The new partition takes effect on the next
    engine init (no in-process shard rebuild — matches upstream).

Repartition algorithm (simplified upstream-equivalent):
  1. Sort clusters by access_count desc.
  2. Round-robin assign top `target_gpu_clusters` to `num_shards` shards
     (load balance by access count, not by list size — matches upstream
     `_repartition_clusters` simple greedy).
  3. Remaining (cold) clusters → CPU fallback (shard_id == -1).
"""

from __future__ import annotations

import collections
import threading
from pathlib import Path
from typing import Callable, Dict, Optional

from .imap_loader import save_imap_triplets


class SLOAttainmentWindow:
    """Sliding-window SLO attainment tracker.

    Args:
        window_size: # of recent batches to consider (upstream REFRESH_INTERVAL=1000)
        target_ms: per-batch latency budget; a batch is "attained" if latency <= target
        threshold: trigger repartition when mean(attainment) < threshold (upstream 0.9)
    """

    def __init__(self, window_size: int, target_ms: float, threshold: float):
        if window_size <= 0:
            raise ValueError("window_size must be > 0")
        if target_ms <= 0:
            raise ValueError("target_ms must be > 0")
        if not (0.0 < threshold <= 1.0):
            raise ValueError("threshold must be in (0, 1]")
        self._window: collections.deque = collections.deque(maxlen=int(window_size))
        self._target_ms = float(target_ms)
        self._threshold = float(threshold)
        self._lock = threading.Lock()

    @property
    def window_size(self) -> int:
        return int(self._window.maxlen or 0)

    @property
    def filled(self) -> bool:
        return len(self._window) >= int(self._window.maxlen or 0)

    def record(self, latency_ms: float) -> None:
        with self._lock:
            self._window.append(1 if float(latency_ms) <= self._target_ms else 0)

    def attainment(self) -> float:
        with self._lock:
            if not self._window:
                return 1.0
            return float(sum(self._window) / len(self._window))

    def should_repartition(self) -> bool:
        with self._lock:
            if len(self._window) < int(self._window.maxlen or 0):
                return False
            mean_attn = float(sum(self._window) / len(self._window))
        return mean_attn < self._threshold

    def reset(self) -> None:
        with self._lock:
            self._window.clear()


def compute_repartition(
    cluster_access: Dict[int, int],
    nlist: int,
    num_shards: int,
    *,
    gpu_fill_ratio: float = 0.5,
) -> tuple:
    """Generate (list_to_shard, list_id_in_shard) from access counts.

    Greedy round-robin by access count (upstream-equivalent simplified):
      - Take top `nlist * gpu_fill_ratio` hottest clusters
      - Round-robin assign across `num_shards` shards (preserves load balance)
      - Cold clusters → -1 (CPU)

    Args:
        cluster_access: {cluster_id: probe_count}
        nlist: total cluster count
        num_shards: target shard count (>= 1)
        gpu_fill_ratio: fraction of clusters to keep on GPU (default 0.5)

    Returns:
        (list_to_shard, list_id_in_shard): two lists of length nlist (int).
    """
    if num_shards < 1:
        raise ValueError("num_shards must be >= 1")
    if not (0.0 < gpu_fill_ratio <= 1.0):
        raise ValueError("gpu_fill_ratio must be in (0, 1]")

    # Sort clusters by access desc; lists not in cluster_access default to 0
    counts = [(int(lid), int(cluster_access.get(lid, 0))) for lid in range(nlist)]
    counts.sort(key=lambda x: (-x[1], x[0]))

    target_gpu = max(1, int(nlist * gpu_fill_ratio))
    target_gpu = min(target_gpu, nlist)

    list_to_shard = [-1] * nlist
    list_id_in_shard = [-1] * nlist
    per_shard_offset = [0] * num_shards

    for rank, (lid, _) in enumerate(counts[:target_gpu]):
        sid = rank % num_shards
        list_to_shard[lid] = sid
        list_id_in_shard[lid] = per_shard_offset[sid]
        per_shard_offset[sid] += 1

    # cold clusters keep -1 (CPU fallback)
    return list_to_shard, list_id_in_shard


def trigger_repartition_async(
    cluster_access: Dict[int, int],
    nlist: int,
    num_shards: int,
    output_path: str | Path,
    *,
    gpu_fill_ratio: float = 0.5,
    on_complete: Optional[Callable[[Dict], None]] = None,
) -> threading.Thread:
    """Spawn background thread that computes new partition and atomically writes .imap.

    Returns the started Thread (daemon=True). Caller may .join() if needed.
    Exceptions in the worker are swallowed (logged via on_complete payload
    with "error" key).
    """
    def _worker():
        try:
            l2s, lids = compute_repartition(
                cluster_access,
                nlist=nlist,
                num_shards=num_shards,
                gpu_fill_ratio=gpu_fill_ratio,
            )
            summary = save_imap_triplets(
                output_path,
                list_to_shard=l2s,
                list_id_in_shard=lids,
                atomic=True,
            )
            summary["status"] = "ok"
            summary["path"] = str(output_path)
        except Exception as exc:  # noqa: BLE001 - background thread
            summary = {"status": "error", "error": repr(exc), "path": str(output_path)}
        if on_complete is not None:
            try:
                on_complete(summary)
            except Exception:
                pass

    t = threading.Thread(
        target=_worker,
        name="literag-repartition",
        daemon=True,
    )
    t.start()
    return t
