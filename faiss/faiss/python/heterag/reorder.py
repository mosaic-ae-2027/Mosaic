from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from .types import HeteragHistoryEntry


def reorder_assigned_clusters(
    assigned_clusters: np.ndarray,
    centroid_distances: np.ndarray,
    history: Optional[HeteragHistoryEntry],
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """# HedraRAG: stably prioritize historically useful IVF lists."""

    if history is None or assigned_clusters.size == 0:
        return assigned_clusters, centroid_distances, False

    contributing = set(int(x) for x in history.contributing_clusters)
    previous = set(int(x) for x in history.assigned_clusters)
    base_order = np.arange(assigned_clusters.shape[0], dtype=np.int64)
    sorted_order = sorted(
        base_order.tolist(),
        key=lambda idx: (
            0 if int(assigned_clusters[idx]) in contributing else
            1 if int(assigned_clusters[idx]) in previous else
            2,
            idx,
        ),
    )
    order = np.asarray(sorted_order, dtype=np.int64)
    reordered = not np.array_equal(order, base_order)
    return assigned_clusters[order], centroid_distances[order], reordered
