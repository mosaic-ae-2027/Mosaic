"""# HedraRAG: GPU residency helper + top-k stream merger.

Used by [heterag/adapter.py](adapter.py) for the residency × shard split.
The CPU/GPU split helper itself (`split_centroids_by_residency`) was removed
in the 2026-05-09 Part A refactor — its job is now done at a higher layer by
`_effective_list_to_shard` + `literag.routing.route_queries_vectorized`.
"""

from __future__ import annotations

from typing import FrozenSet, Tuple

import numpy as np


def gpu_resident_lists(index, nlist: int) -> FrozenSet[int]:
    """Return the set of IVF list IDs currently held on GPU.

    Wraps `faiss.get_evicted_lists(index)` (canonical hook used across the
    engine). Returns a frozenset for O(1) membership test in the split.
    Empty set if the hook is unavailable (CPU-only mode).
    """
    try:
        import faiss as _faiss
    except ImportError:
        return frozenset()
    if not hasattr(_faiss, "get_evicted_lists"):
        return frozenset()
    try:
        evicted = frozenset(int(x) for x in _faiss.get_evicted_lists(index))
    except Exception:
        return frozenset()
    return frozenset(lid for lid in range(int(nlist)) if lid not in evicted)


def merge_topk_streams(
    scores_a: np.ndarray,
    ids_a: np.ndarray,
    scores_b: np.ndarray,
    ids_b: np.ndarray,
    k: int,
    *,
    keep_max: bool,
) -> Tuple[np.ndarray, np.ndarray]:
    """Merge two (nquery, k) top-k streams into one (nquery, k).

    Concatenate then stable-argsort per row. Identical semantics to the
    upstream `topk_merge` (when called batch-wise). Pad with sentinel:
    -inf (keep_max) or +inf (keep_min) for missing entries; -1 ids.
    """
    if ids_a.shape[0] != ids_b.shape[0]:
        raise ValueError("scores/ids batch dim mismatch")
    nquery = ids_a.shape[0]
    sentinel_score = -np.inf if keep_max else np.inf
    if scores_a.shape[1] == 0:
        # b only
        out_s = np.full((nquery, k), sentinel_score, dtype=np.float32)
        out_i = np.full((nquery, k), -1, dtype=np.int64)
        kk = min(k, scores_b.shape[1])
        out_s[:, :kk] = scores_b[:, :kk]
        out_i[:, :kk] = ids_b[:, :kk]
        return out_s, out_i
    if scores_b.shape[1] == 0:
        out_s = np.full((nquery, k), sentinel_score, dtype=np.float32)
        out_i = np.full((nquery, k), -1, dtype=np.int64)
        kk = min(k, scores_a.shape[1])
        out_s[:, :kk] = scores_a[:, :kk]
        out_i[:, :kk] = ids_a[:, :kk]
        return out_s, out_i

    combined_s = np.concatenate([scores_a, scores_b], axis=1)
    combined_i = np.concatenate([ids_a, ids_b], axis=1)
    if keep_max:
        order = np.argsort(-combined_s, axis=1, kind="stable")[:, :k]
    else:
        order = np.argsort(combined_s, axis=1, kind="stable")[:, :k]
    rows = np.arange(nquery)[:, None]
    return combined_s[rows, order], combined_i[rows, order]
