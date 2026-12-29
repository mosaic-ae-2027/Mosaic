# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""# NOTE: Configuration and stats types for OursSearchAdapter."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Dict, Optional, Tuple


@dataclass
class OursConfig:
    """# NOTE: InfUMA-integrated scheduling adapter configuration."""

    # Staged search config
    nprobe_minibatch: int = 0  # 0 = auto derive from total_nprobe
    reorder_enabled: bool = True
    history_max_entries: int = 2048

    # InfUMA IPC config
    ipc_enabled: bool = True
    residency_tracking_enabled: bool = True

    # Optional callback for external event dispatch
    dispatcher_callback: Optional[Any] = None

    def validate(self, total_nprobe: int) -> None:
        """Validate configuration values."""
        if total_nprobe <= 0:
            raise ValueError("ours strategy requires total_nprobe > 0")
        if self.nprobe_minibatch < 0:
            raise ValueError("ours_nprobe_minibatch must be >= 0")
        if self.history_max_entries <= 0:
            raise ValueError("ours_history_max_entries must be > 0")
        if self.dispatcher_callback is not None and not callable(self.dispatcher_callback):
            raise ValueError("ours_dispatcher_callback must be callable")

    def resolved_stage_size(self, total_nprobe: int) -> int:
        """Resolve the actual stage size for staged search."""
        self.validate(total_nprobe)
        if self.nprobe_minibatch == 0:
            return total_nprobe
        return min(int(self.nprobe_minibatch), int(total_nprobe))


@dataclass
class OursHistoryEntry:
    """# NOTE: Query-local history for stable cluster reordering."""

    assigned_clusters: Tuple[int, ...] = ()
    contributing_clusters: Tuple[int, ...] = ()
    updated_at: float = field(default_factory=time.monotonic)


@dataclass
class OursBatchStats:
    """# NOTE: Cumulative adapter stats for auditing and ablations."""

    batches: int = 0
    stage_searches: int = 0
    reordered_queries: int = 0
    history_updates: int = 0

    # Residency tracking
    residency_snapshots: int = 0
    residency_on_gpu_lists: int = 0
    residency_off_gpu_lists: int = 0

    def on_residency_snapshot(self, snapshot: Dict[str, int]) -> None:
        """Record a residency snapshot."""
        self.residency_snapshots += 1
        self.residency_on_gpu_lists += int(snapshot.get("on_gpu_lists", 0))
        self.residency_off_gpu_lists += int(snapshot.get("off_gpu_lists", 0))

    def as_dict(self) -> Dict[str, Any]:
        """Export stats as a dictionary for JSON serialization."""
        return {
            "batches": int(self.batches),
            "stage_searches": int(self.stage_searches),
            "reordered_queries": int(self.reordered_queries),
            "history_updates": int(self.history_updates),
            "residency_snapshots": int(self.residency_snapshots),
            "avg_on_gpu_lists": (
                float(self.residency_on_gpu_lists / self.residency_snapshots)
                if self.residency_snapshots else 0.0
            ),
            "avg_off_gpu_lists": (
                float(self.residency_off_gpu_lists / self.residency_snapshots)
                if self.residency_snapshots else 0.0
            ),
        }
