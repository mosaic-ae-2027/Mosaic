from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Optional


@dataclass
class LiteragConfig:
    """# VectorLiteRAG: faithful upstream-baseline configuration (refactored 2026-05-02).

    Reproduces upstream VectorLiteRAG-AE non-PQ behavior:
      - Single-stage routing: quantize → route_queries_vectorized → per-shard
        threading.Thread + main-thread CPU search → merge_and_rerank
      - .imap-based shard ownership (shard_id == -1 = CPU fallback)
      - SLO-driven background repartition trigger (REFRESH_INTERVAL=1000)
      - Optional dispatcher partial / final events (mirrors upstream outQueue)

    Removed (vs pre-refactor):
      - the legacy hot-list knobs (upstream paper has no such concept)
      - History reorder + topk persistence (upstream has none)
      - Speculation module (upstream has none)
      - per-stage thread-pool (upstream uses long-lived threading.Thread)
      - strict_swap_validation (adapter-only extension)

    NOTE: only non-PQ optimizations are reproduced. FastScan IVFPQ specials
    (implem=12, use_precomputed_table=True) are explicitly out of scope.
    """

    enabled: bool = False

    # Single-stage compatibility knob (0 = single stage = total_nprobe; matches upstream)
    nprobe_minibatch: int = 0

    # IVF-Flat-only gate (FastScan IVFPQ optimizations are out of scope)
    ivf_flat_only: bool = True

    # Stats hooks
    swap_stats_enabled: bool = True

    # Optional dispatcher (partial after CPU done, final after GPU merge — mirrors upstream)
    dispatcher_enabled: bool = False
    dispatcher_callback: Optional[Any] = None

    # SLO monitoring + background repartition trigger
    slo_target_ms: float = 100.0
    slo_attainment_threshold: float = 0.9
    repartition_interval: int = 1000      # upstream REFRESH_INTERVAL
    repartition_output_path: Optional[str] = None  # None disables persistence
    repartition_gpu_fill_ratio: float = 0.5

    def validate(self, total_nprobe: int, gpu_eviction_supported: Optional[bool]) -> None:
        if total_nprobe <= 0:
            raise ValueError("vectorliterag requires total_nprobe > 0")
        if self.nprobe_minibatch < 0:
            raise ValueError("vectorliterag_nprobe_minibatch must be >= 0")
        if self.dispatcher_callback is not None and not callable(self.dispatcher_callback):
            raise ValueError("vectorliterag_dispatcher_callback must be callable")
        if self.slo_target_ms <= 0:
            raise ValueError("vectorliterag_slo_target_ms must be > 0")
        if not (0.0 < float(self.slo_attainment_threshold) <= 1.0):
            raise ValueError("vectorliterag_slo_attainment_threshold must be in (0, 1]")
        if self.repartition_interval <= 0:
            raise ValueError("vectorliterag_repartition_interval must be > 0")
        if not (0.0 < float(self.repartition_gpu_fill_ratio) <= 1.0):
            raise ValueError("vectorliterag_repartition_gpu_fill_ratio must be in (0, 1]")

    def resolved_stage_size(self, total_nprobe: int) -> int:
        if total_nprobe <= 0:
            raise ValueError("vectorliterag requires total_nprobe > 0")
        if self.nprobe_minibatch == 0:
            return int(total_nprobe)
        return min(int(self.nprobe_minibatch), int(total_nprobe))


@dataclass
class LiteragBatchStats:
    """# VectorLiteRAG: cumulative stats for audits and ablations.

    NOTE: (refactor 2026-05-02) Dropped the legacy speculation/history/hot-list/
    effective-nprobe counters. Added SLO attainment + repartition counters.
    """

    batches: int = 0
    stage_searches: int = 0   # always 1 per call now (single-stage upstream model)

    # Routing
    routed_probe_count: int = 0
    route_total_probe_slots: int = 0
    skipped_shard_count: int = 0

    # Per-path counters
    cpu_stage_searches: int = 0
    gpu_stage_searches: int = 0
    cpu_stage_time_ms: float = 0.0
    gpu_stage_time_ms: float = 0.0

    # Dispatcher events
    dispatcher_partial_events: int = 0
    dispatcher_final_events: int = 0

    # Residency snapshot
    residency_snapshots: int = 0
    residency_on_gpu_lists: int = 0
    residency_off_gpu_lists: int = 0
    residency_off_gpu_bytes: int = 0

    # SLO + repartition
    slo_recorded_batches: int = 0
    slo_attainment_last: float = 0.0
    repartition_triggered_count: int = 0

    def on_route_stats(
        self,
        *,
        routed_probe_count: int,
        total_probe_slots: int,
        skipped_shard_count: int,
    ) -> None:
        self.routed_probe_count += int(routed_probe_count)
        self.route_total_probe_slots += int(total_probe_slots)
        self.skipped_shard_count += int(skipped_shard_count)

    def on_stage_timing(
        self,
        *,
        cpu_ms: float,
        gpu_ms: float,
    ) -> None:
        if cpu_ms > 0:
            self.cpu_stage_searches += 1
            self.cpu_stage_time_ms += float(cpu_ms)
        if gpu_ms > 0:
            self.gpu_stage_searches += 1
            self.gpu_stage_time_ms += float(gpu_ms)

    def on_residency_snapshot(self, snapshot: dict) -> None:
        self.residency_snapshots += 1
        self.residency_on_gpu_lists += int(snapshot.get("on_gpu_lists", 0))
        self.residency_off_gpu_lists += int(snapshot.get("off_gpu_lists", 0))
        self.residency_off_gpu_bytes += int(snapshot.get("off_gpu_bytes", 0))

    def as_dict(self) -> Dict[str, Any]:
        snapshots = int(self.residency_snapshots)
        avg_on_gpu = float(self.residency_on_gpu_lists / snapshots) if snapshots else 0.0
        avg_off_gpu = float(self.residency_off_gpu_lists / snapshots) if snapshots else 0.0
        avg_off_gpu_bytes = (
            float(self.residency_off_gpu_bytes / snapshots) if snapshots else 0.0
        )
        route_coverage = (
            float(self.routed_probe_count / self.route_total_probe_slots)
            if self.route_total_probe_slots
            else 0.0
        )
        return {
            "batches": int(self.batches),
            "stage_searches": int(self.stage_searches),
            "routed_probe_count": int(self.routed_probe_count),
            "route_total_probe_slots": int(self.route_total_probe_slots),
            "route_coverage": route_coverage,
            "skipped_shard_count": int(self.skipped_shard_count),
            "cpu_stage_searches": int(self.cpu_stage_searches),
            "gpu_stage_searches": int(self.gpu_stage_searches),
            "cpu_stage_time_ms": float(self.cpu_stage_time_ms),
            "gpu_stage_time_ms": float(self.gpu_stage_time_ms),
            "dispatcher_partial_events": int(self.dispatcher_partial_events),
            "dispatcher_final_events": int(self.dispatcher_final_events),
            "residency_snapshots": snapshots,
            "avg_on_gpu_lists": avg_on_gpu,
            "avg_off_gpu_lists": avg_off_gpu,
            "avg_off_gpu_bytes": avg_off_gpu_bytes,
            "slo_recorded_batches": int(self.slo_recorded_batches),
            "slo_attainment_last": float(self.slo_attainment_last),
            "repartition_triggered_count": int(self.repartition_triggered_count),
        }
