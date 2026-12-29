"""Session clustering registry (Session-Aware V3 Phase 2 / A6).

See docs/session_aware_v3_AUDIT.md §2.2 and docs/session_aware_formalization.md §3.4.

This module implements the strongest single-ablation optimization from the V3
study (+34% hit @ 5GB over V2 baseline): **group sessions by first-query
similarity (jaccard over probe sets), then share a per-group footprint pool**
that augments every session's eviction protect set.

Intuition: individual agent sessions have only 2-3 steps, so per-session EWMA
footprint rarely converges. Grouping 8 clusters of ~120 sessions each means
every group footprint aggregates signal from ~100 observations, producing a
much stronger popularity signal than per-session alone.

Interfaces:
    * ``assign(session_id, first_probes)`` — idempotent: first call picks the
      nearest existing centroid (jaccard) or creates a new one (if below
      ``min_jaccard_new_cluster`` AND <k clusters); subsequent calls update
      the centroid incrementally.
    * ``update_group_footprint(session_id, list_ids)`` — EWMA merge of the
      session's recent probes into its cluster's shared footprint.
    * ``get_all_group_protect()`` — union of top-K footprint per cluster;
      used by eviction (conservative: no session context needed).
    * ``get_group_protect(session_id)`` — single session's cluster (if known).

Thread-safe via single internal mutex. Bounded state: centroid size capped,
group footprint pruned below 1e-3 score.
"""
from __future__ import annotations

import threading
from typing import Dict, FrozenSet, Iterable, List, Optional, Set


class SessionClusterRegistry:
    """A6: jaccard-based session clustering + group-shared footprint.

    Invariants (cross-ref AUDIT §2.2):
      * INV-A6-2: assign() idempotent per session_id
      * INV-A6-3: cluster_count() <= k
      * INV-A6-4: |centroid| <= centroid_max_size
      * INV-A6-5: |get_all_group_protect()| <= k * group_top_k
      * INV-A6-6: all public methods thread-safe

    Parameters:
      k: maximum number of clusters (groups). Typical = 8 for agent workloads.
      min_jaccard_new_cluster: if best-match jaccard < this AND cluster_count
         < k, create a new cluster; otherwise assign to best match and update
         centroid. Default 0.1 gives moderate bucket sprawl.
      centroid_max_size: cap on the centroid set — prevents unbounded growth
         when a cluster accumulates unrelated probes over many sessions.
      group_top_k: max entries returned in each cluster's group protect set.
         Default 128 keeps the protect set bounded for agent workloads.
    """

    def __init__(
        self,
        k: int = 8,
        min_jaccard_new_cluster: float = 0.1,
        centroid_max_size: int = 1024,
        group_top_k: int = 128,
        ewma_alpha: float = 0.3,
        prune_below: float = 1e-3,
    ):
        if k <= 0:
            raise ValueError("k must be > 0")
        if not (0.0 <= min_jaccard_new_cluster <= 1.0):
            raise ValueError("min_jaccard_new_cluster must be in [0, 1]")
        if centroid_max_size <= 0:
            raise ValueError("centroid_max_size must be > 0")
        if group_top_k <= 0:
            raise ValueError("group_top_k must be > 0")
        if not (0.0 < ewma_alpha <= 1.0):
            raise ValueError("ewma_alpha must be in (0, 1]")

        self._k = int(k)
        self._min_j = float(min_jaccard_new_cluster)
        self._centroid_cap = int(centroid_max_size)
        self._group_top_k = int(group_top_k)
        self._alpha = float(ewma_alpha)
        self._decay = 1.0 - self._alpha
        self._prune_below = float(prune_below)

        # sid -> cluster_id
        self._assignment: Dict[str, int] = {}
        # cluster_id -> centroid set (union of representative probes)
        self._centroids: List[Set[int]] = []
        # cluster_id -> {lid: EWMA score}
        self._group_footprint: List[Dict[int, float]] = []

        self._lock = threading.Lock()

    def assign(
        self, session_id: str, first_probes: Iterable[int]
    ) -> int:
        """Assign session to nearest cluster by jaccard, or create new.

        INV-A6-2: called with the same ``session_id`` always returns the same
        cluster_id (may still update the centroid of that cluster).
        """
        if not session_id:
            raise ValueError("session_id must be non-empty")
        probes = set(int(x) for x in first_probes)
        with self._lock:
            existing = self._assignment.get(session_id)
            if existing is not None:
                # Idempotent return — optionally refresh centroid with new probes
                self._update_centroid_locked(existing, probes)
                return existing

            if not self._centroids:
                # First session: create cluster 0
                self._centroids.append(set(probes))
                self._group_footprint.append({})
                self._assignment[session_id] = 0
                return 0

            # Find best jaccard match
            best_cid, best_j = 0, -1.0
            for i, c in enumerate(self._centroids):
                if not c and not probes:
                    j = 1.0
                else:
                    inter = len(probes & c)
                    union = max(1, len(probes | c))
                    j = inter / union
                if j > best_j:
                    best_j = j
                    best_cid = i

            # Decide: create new cluster or join best existing
            if (
                best_j < self._min_j
                and len(self._centroids) < self._k
            ):
                self._centroids.append(set(probes))
                self._group_footprint.append({})
                best_cid = len(self._centroids) - 1
            else:
                self._update_centroid_locked(best_cid, probes)

            self._assignment[session_id] = best_cid
            return best_cid

    def _update_centroid_locked(self, cid: int, probes: Set[int]) -> None:
        """Merge ``probes`` into centroid[cid]; cap size."""
        c = self._centroids[cid]
        c.update(probes)
        if len(c) > self._centroid_cap:
            # Deterministic cap: keep smallest list IDs (stable across restarts).
            # Random sampling would be more semantically correct but introduces
            # nondeterminism. For centroid matching purposes the bias is minor.
            self._centroids[cid] = set(sorted(c)[: self._centroid_cap])

    def update_group_footprint(
        self, session_id: str, list_ids: Iterable[int]
    ) -> None:
        """EWMA-merge session's observed probes into its cluster's footprint.

        No-op if session has not been ``assign``ed yet.
        """
        with self._lock:
            cid = self._assignment.get(session_id)
            if cid is None:
                return
            fp = self._group_footprint[cid]
            # Decay all existing entries
            for lid in list(fp.keys()):
                fp[lid] *= self._decay
                if fp[lid] < self._prune_below:
                    del fp[lid]
            # Increment observed ones
            for lid in list_ids:
                try:
                    key = int(lid)
                except (TypeError, ValueError):
                    continue
                fp[key] = fp.get(key, 0.0) + self._alpha

    def get_group_protect(self, session_id: str) -> FrozenSet[int]:
        """Return the top-K group footprint for ``session_id``'s cluster.

        Empty frozenset if the session is unassigned or the footprint is empty.
        """
        with self._lock:
            cid = self._assignment.get(session_id)
            if cid is None:
                return frozenset()
            return self._top_k_locked(self._group_footprint[cid])

    def get_all_group_protect(self) -> FrozenSet[int]:
        """Return the union of top-K footprint across ALL clusters.

        Used by eviction when no session context is available (e.g. shrink).
        INV-A6-5: bounded by k * group_top_k.
        """
        with self._lock:
            protect: Set[int] = set()
            for fp in self._group_footprint:
                protect.update(self._top_k_locked(fp))
            return frozenset(protect)

    def _top_k_locked(self, fp: Dict[int, float]) -> FrozenSet[int]:
        if not fp:
            return frozenset()
        if len(fp) <= self._group_top_k:
            return frozenset(fp.keys())
        top = sorted(fp.items(), key=lambda kv: kv[1], reverse=True)[
            : self._group_top_k
        ]
        return frozenset(lid for lid, _ in top)

    # --- Observability helpers ---

    def cluster_count(self) -> int:
        with self._lock:
            return len(self._centroids)

    def session_count(self) -> int:
        with self._lock:
            return len(self._assignment)

    def sessions_per_cluster(self) -> Dict[int, int]:
        """Return a snapshot mapping cluster_id -> #sessions assigned."""
        with self._lock:
            out: Dict[int, int] = {}
            for sid, cid in self._assignment.items():
                out[cid] = out.get(cid, 0) + 1
            return out

    def cluster_of(self, session_id: str) -> Optional[int]:
        with self._lock:
            return self._assignment.get(session_id)
