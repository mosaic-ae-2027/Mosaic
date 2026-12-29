from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional, Tuple


@dataclass
class HeteragConfig:
    """# HedraRAG: faithful upstream configuration.

    NOTE: (refactor 2026-05-02) Stripped of AGInf-Mem-only extensions
    (the old residency knobs, the fixed-stage and score-margin speculation
    judgements, the speculative-correction dispatcher events, and the 6-level
    history key). Reproduces upstream HedraRAG_AE behavior: uniform
    nprobe_minibatch staged search with heap continuation, CPU/GPU cluster
    split, filler-style speculation, flat qid history. Static onloading is
    delegated to FrequencyPlacementStrategy at engine init time (see
    engine.config.gpu_ivf_placement_strategy).
    """

    # Stage size (uniform minibatch; 0 = single stage = total_nprobe)
    nprobe_minibatch: int = 0

    # History-driven cluster reordering (hit_cluster > old_assigned > others)
    reorder_enabled: bool = True
    history_max_entries: int = 2048

    # CPU/GPU cluster split (upstream: hete_engine_spec_onloading.py:266-278)
    # When True, per-stage centroids are partitioned by faiss.get_evicted_lists:
    # GPU-resident lists go through the GPU IVF index, others through engine._cpu_index.
    cpu_gpu_split_enabled: bool = True

    # Filler-style speculation (upstream: hete_engine_spec.py:325-347)
    # When > 0 and nquery < spec_total_size, the lowest-progress queries are
    # emitted with is_spec=True via dispatcher_callback "final" payload.
    spec_total_size: int = 0

    # Optional dispatcher callback (single "final" event with is_spec array)
    dispatcher_callback: Optional[Any] = None

    def validate(self, total_nprobe: int) -> None:
        if total_nprobe <= 0:
            raise ValueError("total_nprobe must be > 0 for HedraRAG")
        if self.nprobe_minibatch < 0:
            raise ValueError("heterag_nprobe_minibatch must be >= 0")
        if self.history_max_entries <= 0:
            raise ValueError("heterag_history_max_entries must be > 0")
        if self.spec_total_size < 0:
            raise ValueError("heterag_spec_total_size must be >= 0")
        if self.dispatcher_callback is not None and not callable(self.dispatcher_callback):
            raise ValueError("heterag_dispatcher_callback must be callable")

    def resolved_stage_size(self, total_nprobe: int) -> int:
        self.validate(total_nprobe)
        if self.nprobe_minibatch == 0:
            return total_nprobe
        return min(int(self.nprobe_minibatch), int(total_nprobe))


@dataclass
class HeteragHistoryEntry:
    """# HedraRAG: per-qid history (flat qid keying, upstream-faithful).

    Mirrors upstream `EmbeddingInfo` (hete_engine_spec.py:209-220):
    contributing_clusters = clusters that produced final top-k hits;
    assigned_clusters = clusters previously seen.
    Reorder priority: contributing > assigned > others.
    """

    assigned_clusters: Tuple[int, ...] = ()
    contributing_clusters: Tuple[int, ...] = ()
    updated_at: float = field(default_factory=time.monotonic)


@dataclass
class HeteragBatchStats:
    """# HedraRAG: cumulative stats for audits and ablations.

    NOTE: (refactor 2026-05-02) Dropped the old residency-policy counters and
    the dispatcher speculative/correction event counters; renamed the legacy
    speculation_* counters to filler_* to reflect upstream filler-style
    semantics; added cpu/gpu split counters.
    """

    batches: int = 0
    stage_searches: int = 0
    reordered_queries: int = 0

    # CPU/GPU split (per upstream has_cluster() routing)
    cpu_split_lists: int = 0
    gpu_split_lists: int = 0

    # Filler-style speculation (per upstream spec_exec)
    filler_emitted: int = 0       # # of queries marked is_spec=True
    filler_corrected: int = 0     # # of filler queries that turned out wrong

    # Single-event dispatcher (only "final")
    dispatcher_final_events: int = 0

    def as_dict(self) -> dict:
        emitted = int(self.filler_emitted)
        correct_rate = (
            float(1.0 - self.filler_corrected / emitted) if emitted else 0.0
        )
        return {
            "batches": int(self.batches),
            "stage_searches": int(self.stage_searches),
            "reordered_queries": int(self.reordered_queries),
            "cpu_split_lists": int(self.cpu_split_lists),
            "gpu_split_lists": int(self.gpu_split_lists),
            "filler_emitted": emitted,
            "filler_corrected": int(self.filler_corrected),
            "filler_correct_rate": correct_rate,
            "dispatcher_final_events": int(self.dispatcher_final_events),
        }
