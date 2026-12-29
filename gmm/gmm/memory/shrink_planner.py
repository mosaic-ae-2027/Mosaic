"""
Coordinated-shrink planner for multi-GPU Faiss deployments (Phase 3, T-G).

The planner consumes the layout snapshot produced by
``FaissConnector.get_pool_layout()`` (T-F) and emits a two-stage plan:

    1. *Per-GPU eviction* — the cold pool chunks that must be released to
       make ``target_pool_bytes`` feasible on each device.  Their resident
       lists will be evicted to CPU before the SHM ``total_size`` write so
       the C++ ``chunkAwareEvict_`` path has nothing left to do (avoiding
       the audit-flagged unguided-eviction problem).

    2. *Inter-GPU migration* — list-level moves that flatten the residual
       hot data across GPUs so each device retains roughly the same volume
       of live IVF data after shrink (balanced hot-data residency across
       shards).

INV-1c: this module is pure Python and never writes SHM.  All side effects
are deferred to the executor (T-J).

INV-7: NVLink is preferred but not required — when peer access is False the
planner still produces a valid plan; the executor falls back to CPU staging.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

logger = logging.getLogger(__name__)

# A small floor so percent-based tolerance never becomes 0 on tiny inputs
# (which would force exact equality and reject feasible plans).
_MIN_TOLERANCE_BYTES = 1 << 20  # 1 MiB


@dataclass
class MigrationStep:
    """A single list-level inter-GPU migration ordered by the planner."""

    list_id: int
    src_gpu: int
    dst_gpu: int
    bytes: int

    def to_dict(self) -> Dict[str, int]:
        return {
            "list_id": int(self.list_id),
            "src_gpu": int(self.src_gpu),
            "dst_gpu": int(self.dst_gpu),
            "bytes": int(self.bytes),
        }


@dataclass
class GpuShrinkPlan:
    """Per-GPU outcome of the eviction + (post-balance) residual computation."""

    gpu_index: int
    device_id: int
    target_pool_bytes: int
    pool_total_bytes_before: int

    evict_chunk_ids: List[int] = field(default_factory=list)
    evict_list_ids: List[int] = field(default_factory=list)
    keep_chunk_ids: List[int] = field(default_factory=list)

    # Residual *list data* bytes before/after the migration plan executes.
    # ``pre_residual_bytes`` is what remains after Phase-1 cold eviction on
    # this GPU alone; ``post_residual_bytes`` reflects the inter-GPU moves
    # planned in Phase 2.
    pre_residual_bytes: int = 0
    post_residual_bytes: int = 0

    # True when the keep set's chunk total fits within target_pool_bytes.
    feasible: bool = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "gpu_index": int(self.gpu_index),
            "device_id": int(self.device_id),
            "target_pool_bytes": int(self.target_pool_bytes),
            "pool_total_bytes_before": int(self.pool_total_bytes_before),
            "evict_chunk_ids": [int(x) for x in self.evict_chunk_ids],
            "evict_list_ids": [int(x) for x in self.evict_list_ids],
            "keep_chunk_ids": [int(x) for x in self.keep_chunk_ids],
            "pre_residual_bytes": int(self.pre_residual_bytes),
            "post_residual_bytes": int(self.post_residual_bytes),
            "feasible": bool(self.feasible),
        }


@dataclass
class ShrinkPlan:
    """Complete coordinated-shrink plan."""

    per_gpu: Dict[int, GpuShrinkPlan]
    migrations: List[MigrationStep]
    feasible: bool
    summary: Dict[str, Any]

    def is_noop(self) -> bool:
        """True when no eviction and no migration are required."""
        if self.migrations:
            return False
        return all(
            not p.evict_list_ids and not p.evict_chunk_ids
            for p in self.per_gpu.values()
        )

    def to_dict(self) -> Dict[str, Any]:
        return {
            "per_gpu": {
                str(k): v.to_dict() for k, v in self.per_gpu.items()
            },
            "migrations": [m.to_dict() for m in self.migrations],
            "feasible": bool(self.feasible),
            "summary": dict(self.summary),
        }


class ShrinkPlanner:
    """Plan coordinated multi-GPU shrink operations."""

    def __init__(
        self,
        imbalance_threshold_pct: float = 5.0,
        min_tolerance_bytes: int = _MIN_TOLERANCE_BYTES,
        prefer_peer_access: bool = True,
    ):
        if imbalance_threshold_pct < 0:
            raise ValueError("imbalance_threshold_pct must be non-negative")
        self._threshold_pct = float(imbalance_threshold_pct)
        self._min_tol = int(min_tolerance_bytes)
        self._prefer_peer_access = bool(prefer_peer_access)

    # ------------------------------------------------------------------ #
    # Public API
    # ------------------------------------------------------------------ #
    def plan(
        self,
        layout: Dict[str, Any],
        per_gpu_target: Dict[int, int],
    ) -> ShrinkPlan:
        """Produce a coordinated-shrink plan.

        Args:
            layout: payload returned by
                ``FaissConnector.get_pool_layout()``.  Keys are stringified
                shard indices; ``"__meta__"`` carries peer-access matrix.
            per_gpu_target: post-shrink target *pool* (chunk) bytes for each
                GPU index (NOT device id).  ``target`` is the new pool
                capacity, NOT including fixed overhead (temp_mem + pinned).

        Returns:
            ShrinkPlan with per-GPU eviction lists and inter-GPU migration
            steps.  ``feasible == False`` means the planner couldn't reach
            the imbalance threshold (caller should still execute the plan
            — partial balance is better than none — but should log).
        """
        gpu_indices = self._collect_gpu_indices(layout)
        if not gpu_indices:
            return ShrinkPlan(
                per_gpu={},
                migrations=[],
                feasible=True,
                summary={"reason": "no GPUs in layout"},
            )

        # --- Phase 1: per-GPU cold-chunk eviction ------------------------
        per_gpu: Dict[int, GpuShrinkPlan] = {}
        for g in gpu_indices:
            per_gpu[g] = self._plan_gpu_eviction(
                gpu_index=g,
                shard_layout=layout[str(g)],
                target_pool_bytes=int(per_gpu_target.get(g, 0)),
            )

        # --- Phase 2: inter-GPU residual balancing -----------------------
        residuals = {g: per_gpu[g].pre_residual_bytes for g in gpu_indices}
        total_resident = sum(residuals.values())
        n = len(gpu_indices)
        mean_resid = total_resident // n if n > 0 else 0
        tolerance = max(
            self._min_tol,
            int(mean_resid * self._threshold_pct / 100.0),
        )

        peer_matrix = self._extract_peer_matrix(layout, n)
        donatable = self._build_donatable_pools(layout, per_gpu, gpu_indices)

        migrations: List[MigrationStep] = self._balance_residuals(
            gpu_indices=gpu_indices,
            residuals=residuals,
            mean_resid=mean_resid,
            tolerance=tolerance,
            donatable=donatable,
            peer_matrix=peer_matrix,
        )

        for g in gpu_indices:
            per_gpu[g].post_residual_bytes = residuals[g]

        feasible = (
            all(p.feasible for p in per_gpu.values())
            and all(
                abs(residuals[g] - mean_resid) <= tolerance
                for g in gpu_indices
            )
        )

        return ShrinkPlan(
            per_gpu=per_gpu,
            migrations=migrations,
            feasible=feasible,
            summary={
                "n_gpus": n,
                "total_resident_before": int(
                    sum(per_gpu[g].pre_residual_bytes for g in gpu_indices)
                ),
                "total_resident_after": int(sum(residuals.values())),
                "mean_residual": int(mean_resid),
                "tolerance_bytes": int(tolerance),
                "n_migrations": len(migrations),
                "n_evictions": int(
                    sum(len(p.evict_list_ids) for p in per_gpu.values())
                ),
            },
        )

    # ------------------------------------------------------------------ #
    # Phase 1: per-GPU eviction selection
    # ------------------------------------------------------------------ #
    @staticmethod
    def _plan_gpu_eviction(
        gpu_index: int,
        shard_layout: Dict[str, Any],
        target_pool_bytes: int,
    ) -> GpuShrinkPlan:
        chunks: List[Dict[str, Any]] = list(shard_layout.get("chunks", []))
        device_id = int(shard_layout.get("device_id", 0))
        pool_total = int(shard_layout.get("pool_total_bytes", 0))

        plan = GpuShrinkPlan(
            gpu_index=gpu_index,
            device_id=device_id,
            target_pool_bytes=int(target_pool_bytes),
            pool_total_bytes_before=pool_total,
        )

        if not chunks:
            plan.feasible = (target_pool_bytes >= 0)
            return plan

        sum_total = sum(int(c.get("total_bytes", 0)) for c in chunks)

        # No-shrink case: nothing to evict on this GPU.
        if target_pool_bytes >= sum_total:
            plan.keep_chunk_ids = [int(c["chunk_id"]) for c in chunks]
            plan.pre_residual_bytes = sum(
                int(b) for c in chunks for b in c.get("list_bytes", [])
            )
            plan.feasible = True
            return plan

        # Eviction case: drop coldest chunks first until the kept set fits.
        # Sort by activation_score asc, then chunk_id for determinism.
        ordered = sorted(
            chunks,
            key=lambda c: (
                float(c.get("activation_score", 0.0)),
                int(c.get("chunk_id", 0)),
            ),
        )
        evict_set: List[Dict[str, Any]] = []
        evict_sum = 0
        kept_sum = sum_total
        for c in ordered:
            if kept_sum <= target_pool_bytes:
                break
            evict_set.append(c)
            tb = int(c.get("total_bytes", 0))
            evict_sum += tb
            kept_sum -= tb

        evict_chunk_ids = {int(c["chunk_id"]) for c in evict_set}
        keep_chunks = [
            c for c in chunks
            if int(c["chunk_id"]) not in evict_chunk_ids
        ]

        plan.evict_chunk_ids = sorted(evict_chunk_ids)
        plan.evict_list_ids = [
            int(lid)
            for c in evict_set
            for lid in c.get("list_ids", [])
        ]
        plan.keep_chunk_ids = sorted(int(c["chunk_id"]) for c in keep_chunks)
        plan.pre_residual_bytes = sum(
            int(b)
            for c in keep_chunks
            for b in c.get("list_bytes", [])
        )
        # Feasibility: kept chunks must fit within the new pool capacity.
        plan.feasible = (kept_sum <= target_pool_bytes)
        if not plan.feasible:
            logger.warning(
                "[ShrinkPlanner] GPU %d cannot reach target %d bytes; "
                "remaining chunks total %d bytes (probably full of hot data).",
                gpu_index, target_pool_bytes, kept_sum,
            )
        return plan

    # ------------------------------------------------------------------ #
    # Phase 2: residual balancing
    # ------------------------------------------------------------------ #
    @staticmethod
    def _build_donatable_pools(
        layout: Dict[str, Any],
        per_gpu: Dict[int, GpuShrinkPlan],
        gpu_indices: Sequence[int],
    ) -> Dict[int, List[Tuple[float, int, int, int]]]:
        """For each GPU, build a sorted candidate pool of (score, lid, bytes,
        chunk_id) for lists living in *kept* chunks.  Sorted ascending by
        per-list activation score so the planner gives away the weakest-hot
        lists first.
        """
        pools: Dict[int, List[Tuple[float, int, int, int]]] = {}
        for g in gpu_indices:
            shard = layout.get(str(g), {})
            keep_set = set(per_gpu[g].keep_chunk_ids)
            cands: List[Tuple[float, int, int, int]] = []
            for c in shard.get("chunks", []):
                if int(c.get("chunk_id", -1)) not in keep_set:
                    continue
                list_ids = c.get("list_ids", []) or []
                list_bytes = c.get("list_bytes", []) or []
                if not list_ids:
                    continue
                # Approximate per-list score by uniformly distributing the
                # chunk's aggregated activation_score across its lists.  The
                # layout RPC could expose per-list scores later; for now this
                # is a sound, monotonic proxy.
                score = float(c.get("activation_score", 0.0))
                avg = score / max(1, len(list_ids))
                for lid, by in zip(list_ids, list_bytes):
                    cands.append(
                        (avg, int(lid), int(by), int(c["chunk_id"]))
                    )
            cands.sort()  # asc by score, then by lid (tuple ordering)
            pools[g] = cands
        return pools

    @staticmethod
    def _extract_peer_matrix(
        layout: Dict[str, Any], n: int
    ) -> List[List[bool]]:
        meta = layout.get("__meta__", {}) or {}
        raw = meta.get("peer_access_matrix", None)
        if not raw or len(raw) != n:
            # Default: assume only self-access (CPU staging fallback path).
            return [[i == j for j in range(n)] for i in range(n)]
        # Defensive copy + size sanity check.
        out: List[List[bool]] = []
        for row in raw:
            if len(row) != n:
                return [[i == j for j in range(n)] for i in range(n)]
            out.append([bool(x) for x in row])
        return out

    def _balance_residuals(
        self,
        gpu_indices: Sequence[int],
        residuals: Dict[int, int],
        mean_resid: int,
        tolerance: int,
        donatable: Dict[int, List[Tuple[float, int, int, int]]],
        peer_matrix: List[List[bool]],
    ) -> List[MigrationStep]:
        n = len(gpu_indices)
        migrations: List[MigrationStep] = []
        if n <= 1:
            return migrations

        # Map gpu_index -> position in matrix.  ``gpu_indices`` is sorted by
        # the caller; matrix is indexed by the same order.
        idx_pos = {g: i for i, g in enumerate(gpu_indices)}

        # Per outer iteration: pick the most-over GPU and deal out its
        # surplus across all under GPUs (most-deficit first, with peer-
        # access preference) before re-evaluating the gap landscape.  This
        # avoids the failure mode where a single src→dst transaction
        # over-fills one under GPU while leaving another starved.
        max_iter = sum(len(c) for c in donatable.values()) + n * n + 1
        it = 0
        while it < max_iter:
            it += 1
            gaps = {g: residuals[g] - mean_resid for g in gpu_indices}
            over = [g for g, d in gaps.items() if d > tolerance]
            under = [g for g, d in gaps.items() if d < -tolerance]
            if not over or not under:
                break

            # Largest surplus first.
            over.sort(key=lambda g: gaps[g], reverse=True)
            src = over[0]
            # Order under GPUs: (1) peer access from src first, then
            # (2) by deficit magnitude desc.  This delivers NVLink-eligible
            # destinations preferentially (INV-7) without ever skipping a
            # legitimate under GPU.
            si = idx_pos[src]
            row = peer_matrix[si] if si < len(peer_matrix) else []

            def _peer_key(g: int) -> Tuple[int, int]:
                ci = idx_pos[g]
                has_peer = bool(
                    self._prefer_peer_access
                    and ci < len(row)
                    and row[ci]
                )
                # Tuple: (-has_peer because Python sorts asc), gap (asc → most-deficit first)
                return (0 if has_peer else 1, gaps[g])

            ordered_under = sorted(under, key=_peer_key)

            total_moved_this_round = 0
            for dst in ordered_under:
                src_gap = residuals[src] - mean_resid
                dst_def = mean_resid - residuals[dst]
                if src_gap <= tolerance:
                    break  # src no longer over after this round
                if dst_def <= tolerance:
                    continue  # this dst was filled by an earlier dst
                target_move = min(src_gap, dst_def)
                moved = self._migrate_until(
                    src=src,
                    dst=dst,
                    target_move=target_move,
                    tolerance=tolerance,
                    donatable=donatable,
                    migrations=migrations,
                )
                if moved <= 0:
                    continue
                residuals[src] -= moved
                residuals[dst] += moved
                total_moved_this_round += moved

            if total_moved_this_round <= 0:
                # Couldn't move anything this round; drop src to avoid
                # an infinite loop (granular-list dead end).
                donatable[src] = []
                continue

        return migrations

    @staticmethod
    def _migrate_until(
        src: int,
        dst: int,
        target_move: int,
        tolerance: int,
        donatable: Dict[int, List[Tuple[float, int, int, int]]],
        migrations: List[MigrationStep],
    ) -> int:
        """Move lists from ``src`` to ``dst`` until ~``target_move`` bytes
        are migrated.  Skips lists that would overshoot tolerance and
        consumes them in score-asc order.  Returns total bytes moved.

        Two-pass strategy:
          1. Main pass — accept lists fitting within ``target_move + tolerance``.
          2. If no progress was made, try the *smallest* remaining candidate
             when moving it strictly improves balance, i.e. when its size is
             at most ``2 * target_move`` (which guarantees the new dst gap
             does not exceed the old src gap).  This unblocks the chunky-
             list case where every candidate is larger than target_move.
        """
        cands = donatable.get(src, [])
        moved = 0
        kept: List[Tuple[float, int, int, int]] = []
        already_planned = {int(step.list_id) for step in migrations}
        for cand in cands:
            if moved >= target_move:
                kept.append(cand)
                continue
            score, lid, by, ckid = cand
            # Layout snapshots may mention one IVF list in more than one pool
            # chunk while ownership is transitioning.  A list is an atomic
            # migration unit and may appear at most once in a plan; emitting a
            # duplicate makes the Faiss CMM correctly reject the whole donor
            # transaction after eviction has already occurred.
            if int(lid) in already_planned:
                continue
            if by <= 0:
                continue
            # Strict main pass: do not overshoot ``target_move``. Reserving
            # the surplus for the next dst (or for a future iteration) keeps
            # all under GPUs in play. Tolerance overshoot is handled in the
            # second pass below as a deadlock-breaker.
            if moved + by > target_move:
                kept.append(cand)
                continue
            migrations.append(
                MigrationStep(
                    list_id=lid, src_gpu=src, dst_gpu=dst, bytes=by
                )
            )
            already_planned.add(int(lid))
            moved += by

        # Second pass: unblock chunky lists that exceed the main-pass
        # tolerance.  Pick the smallest remaining candidate iff moving it
        # cannot make the imbalance worse than it already is.  Bound
        # ``by <= 2 * target_move`` ensures the new dst gap (by - |dst_gap|
        # in the worst case) does not exceed the old src gap (target_move
        # = min(src_gap, |dst_gap|) ≤ src_gap).
        if moved == 0 and target_move > 0 and kept:
            # Smallest by-byte first.
            best_idx = min(range(len(kept)), key=lambda i: kept[i][2])
            score, lid, by, ckid = kept[best_idx]
            if int(lid) not in already_planned and 0 < by <= 2 * target_move:
                migrations.append(
                    MigrationStep(
                        list_id=lid, src_gpu=src, dst_gpu=dst, bytes=by
                    )
                )
                already_planned.add(int(lid))
                moved += by
                kept.pop(best_idx)

        donatable[src] = kept
        return moved

    # ------------------------------------------------------------------ #
    # Helpers
    # ------------------------------------------------------------------ #
    @staticmethod
    def _collect_gpu_indices(layout: Dict[str, Any]) -> List[int]:
        out: List[int] = []
        for k in layout.keys():
            if k == "__meta__":
                continue
            try:
                out.append(int(k))
            except (TypeError, ValueError):
                continue
        out.sort()
        return out
