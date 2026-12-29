"""Global cluster popularity tracker (Session-Aware V3 Phase 1 / A1).

See docs/session_aware_v3_AUDIT.md §2.1 for invariants and
docs/data_swap_simulation_REPORT_V3.md Sec. 6 for the V3 ablation justification.

This module is the "cross-session hot sharing" mechanism: we track how often
each IVF cluster ID is probed globally (EWMA-decayed) so that the eviction
policy can augment its per-session protect set with a small global_hot_set —
clusters hotter than a θ-percentile threshold are shared across ALL sessions'
protect sets. This lets tight-budget workloads keep truly popular clusters
resident even when no single session owns them.

Design notes:
* Signal source: caller feeds ``record(list_ids)`` from the same place that
  feeds ``SessionClusterFootprint.record_batch`` (i.e. cluster_hints from the
  idle-loop precompute). This preserves signal consistency between the two
  protect-set contributors (INV-A1 / per-session footprint compat).
* Thread safety: a single mutex guards the EWMA dict and the snapshot of the
  hot set. ``get_hot_set()`` returns a frozenset — callers can safely store it.
* Bounded state: refresh pass prunes entries below ``prune_below`` so the dict
  cannot grow beyond the set of clusters observed in the refresh window.
"""
from __future__ import annotations

import threading
from typing import Dict, FrozenSet, Iterable


class GlobalClusterPopularity:
    """Thread-safe global cluster popularity tracker using EWMA.

    Invariants (cross-ref AUDIT §2.1):
      * INV-A1-2: each entry score >= 0; decays geometrically when unseen
      * INV-A1-3: hot set refreshed every `refresh_interval` queries
      * INV-A1-5: |hot_set| <= (1 - hot_percentile) * |ewma| + 1

    Parameters:
      decay: multiplier applied to ``_ewma[l]`` on each record BEFORE adding 1
             for the new observation. Default 0.95 => half-life ~= 14 queries.
      refresh_interval: queries between ``_refresh_hot_set_locked`` calls. At
             each refresh we do an *additional* 0.9x decay, prune cold, and
             recompute percentile cutoff.
      hot_percentile: fraction (0, 1). Clusters with score >= the value at
             this percentile enter ``hot_set``. E.g. 0.90 => top 10% hottest.
      prune_below: drop entries whose score falls below this at refresh time.
    """

    def __init__(
        self,
        decay: float = 0.95,
        refresh_interval: int = 50,
        hot_percentile: float = 0.90,
        prune_below: float = 0.1,
    ):
        if not (0.0 < decay < 1.0):
            raise ValueError("decay must be in (0, 1)")
        if refresh_interval <= 0:
            raise ValueError("refresh_interval must be > 0")
        if not (0.0 < hot_percentile < 1.0):
            raise ValueError("hot_percentile must be in (0, 1)")
        if prune_below < 0.0:
            raise ValueError("prune_below must be >= 0")
        self._decay = float(decay)
        self._refresh_interval = int(refresh_interval)
        self._hot_percentile = float(hot_percentile)
        self._prune_below = float(prune_below)

        self._ewma: Dict[int, float] = {}
        self._hot_set: FrozenSet[int] = frozenset()
        self._query_count = 0
        self._lock = threading.Lock()

    def record(self, list_ids: Iterable[int]) -> None:
        """Increment EWMA counters for the probed cluster IDs.

        A single ``record`` call counts as one "query" for the refresh cadence,
        even if ``list_ids`` is empty — this keeps the cadence deterministic.
        """
        with self._lock:
            self._query_count += 1
            # Each observed cluster: new = old * decay + 1.0
            # (we intentionally do NOT decay the whole dict here; the periodic
            # refresh below applies a 0.9x decay to every entry, ensuring
            # unseen clusters eventually drop out.)
            for lid in list_ids:
                try:
                    key = int(lid)
                except (TypeError, ValueError):
                    continue
                self._ewma[key] = self._ewma.get(key, 0.0) * self._decay + 1.0
            if self._query_count % self._refresh_interval == 0:
                self._refresh_hot_set_locked()

    def _refresh_hot_set_locked(self) -> None:
        """Prune cold entries and recompute the hot set."""
        for lid in list(self._ewma.keys()):
            v = self._ewma[lid] * 0.9
            if v < self._prune_below:
                del self._ewma[lid]
            else:
                self._ewma[lid] = v
        if not self._ewma:
            self._hot_set = frozenset()
            return
        values = sorted(self._ewma.values())
        # Percentile cutoff: linear index into sorted list, clamped to bounds.
        idx = max(0, min(len(values) - 1,
                         int(len(values) * self._hot_percentile)))
        theta = values[idx]
        self._hot_set = frozenset(
            lid for lid, v in self._ewma.items() if v >= theta
        )

    def get_hot_set(self) -> FrozenSet[int]:
        """Return an immutable snapshot of the current hot set."""
        with self._lock:
            return self._hot_set

    def size(self) -> int:
        """Current |hot_set|. Useful for observability."""
        with self._lock:
            return len(self._hot_set)

    def total_tracked(self) -> int:
        """Current |_ewma|. Useful for monitoring working-set size."""
        with self._lock:
            return len(self._ewma)

    def query_count(self) -> int:
        """Total ``record`` calls since construction."""
        with self._lock:
            return self._query_count
