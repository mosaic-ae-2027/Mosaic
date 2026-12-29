#!/usr/bin/env python3
"""Stress-test driver for InfUMA expand/shrink commands against Faiss + KVCached.

Model: **paired shrink-expand** at a fixed wall-clock cadence.

Each tick emits one pair of commands — shrink component A by `delta` bytes,
then expand component B by the same `delta` bytes (A != B). The shrinker
role alternates between pairs so each component is stressed in both
directions. This simulates two components sharing a joint budget pool: the
aggregate allocation is conserved by construction, and only cross-component
transfer is exercised.

`--intervals` is the **pair-to-pair cadence**, i.e. one complete switch
cycle (shrink + expand). The N-th pair starts at `t0 + N * interval_s`
regardless of how fast the previous pair finished (fast pairs sleep until
their slot; slow pairs count as "overrun" and start the next pair with no
sleep). Target switch rate = `1 / interval_s`.

Usage:
    python scripts/stress_scale.py \
        --socket /tmp/infuma/infuma.sock \
        --faiss-name faiss-index-0 \
        --kv-name kvcached-0-kvcached_SGLang_12345 \
        --faiss-devices 2,3 \
        --kv-ipc kvcached_SGLang_12345 \
        --out-dir ./results/scale_stress_YYYYMMDD_HHMMSS \
        --intervals 10,8,6,4,2 --duration 300 --seed 42

Legal `delta` per tick:

    delta_max = min(shrinker.current - shrinker.lower,
                    expander.upper   - expander.current)
    delta     = clamp(uniform(5%, 20%) * shrinker.current, 0, delta_max)

Bounds come from live SHM (`used + prealloc`) + registry (`min_guarantee`,
`max_limit`) + Faiss MUB (per-device SHM offset 24, min across devices).

Outputs per interval:
    plan.jsonl           -- pre-generated pair plan (one line per pair)
    trace_faiss.jsonl    -- per-command request/response trace (tagged by pair_seq/role)
    trace_kvcached.jsonl
    mem_timeseries.jsonl -- 250ms SHM samples during the whole window
    scaling_log.json     -- `infuma scaling log --json` snapshot
    summary.md           -- achieved rate + pair outcomes + per-comp buckets + p50/p99
    config.json          -- all inputs + RNG seed
"""

from __future__ import annotations

import argparse
import asyncio
import concurrent.futures
import json
import logging
import mmap
import os
import random
import signal
import statistics
import struct
import sys
import time
from dataclasses import dataclass, field, asdict
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Prefer the local infuma package for InfUMAClient import.
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "infuma"))

try:
    from infuma.cli.client import InfUMAClient
except ImportError as e:  # pragma: no cover
    print(f"ERROR: cannot import infuma.cli.client: {e}", file=sys.stderr)
    print("Run `pip install -e infuma/` first.", file=sys.stderr)
    sys.exit(2)


MiB = 1024 * 1024
GiB = 1024 * 1024 * 1024

# Faiss MemInfoBlock layout: 3x int64 (MEM_INFO_FIELDS) + optional upper_bound.
# offset 0: total_size, offset 8: used_size, offset 16: prealloc_size,
# offset 24: upper_bound_size (MUB, Faiss extension). See infuma/types.py.
SHM_MEMINFO_BASE_SIZE = 24
SHM_MEMINFO_FAISS_SIZE = 32

# KV-specific safety pad to avoid racing with a live used-bytes bump between
# our read_bounds() call and the daemon's actual set_memory_budget write.
# Faiss uses SAFETY_PAD=0 because coordinated-shrink can evict to satisfy
# shrink; kvcached rejects hard (ConnectorError).
SAFETY_PAD_FAISS = 0
SAFETY_PAD_KV = 64 * MiB

STEP_FRAC_MIN = 0.05
STEP_FRAC_MAX = 0.20
MAX_STEP_RETRIES = 3
MEM_SAMPLE_INTERVAL_S = 0.25
COOLDOWN_BETWEEN_INTERVALS_S = 30.0
SHRINK_THRESHOLD_BYTES = 64 * MiB  # clamp noise floor — below this we call it a no-op

logger = logging.getLogger("stress_scale")


# --------------------------------------------------------------------------- #
# SHM readers
# --------------------------------------------------------------------------- #

def _read_mem_info(shm_path: str) -> Optional[Dict[str, int]]:
    """Read MemInfoBlock from /dev/shm/<name>. Returns None if not present."""
    if not os.path.exists(shm_path):
        return None
    try:
        size = os.stat(shm_path).st_size
    except OSError:
        return None
    if size < SHM_MEMINFO_BASE_SIZE:
        return None
    try:
        fd = os.open(shm_path, os.O_RDONLY)
    except OSError:
        return None
    try:
        read_size = SHM_MEMINFO_FAISS_SIZE if size >= SHM_MEMINFO_FAISS_SIZE else SHM_MEMINFO_BASE_SIZE
        mm = mmap.mmap(fd, read_size, access=mmap.ACCESS_READ)
        try:
            total = struct.unpack("=q", mm[0:8])[0]
            used = struct.unpack("=q", mm[8:16])[0]
            prealloc = struct.unpack("=q", mm[16:24])[0]
            mub = struct.unpack("=q", mm[24:32])[0] if read_size >= SHM_MEMINFO_FAISS_SIZE else 0
            return {
                "total": int(total),
                "used": int(used),
                "prealloc": int(prealloc),
                "mub": int(mub),
            }
        finally:
            mm.close()
    finally:
        os.close(fd)


def read_faiss_mem(device_ids: List[int]) -> Dict[int, Dict[str, int]]:
    out: Dict[int, Dict[str, int]] = {}
    for dev in device_ids:
        info = _read_mem_info(f"/dev/shm/faiss_gpu_pool_meminfo_{dev}")
        if info is not None:
            out[dev] = info
    return out


def read_kv_mem(ipc_name: str) -> Optional[Dict[str, int]]:
    return _read_mem_info(f"/dev/shm/{ipc_name}")


# --------------------------------------------------------------------------- #
# Component context + bounds
# --------------------------------------------------------------------------- #

@dataclass
class ComponentContext:
    """Carries everything a dispatcher needs for one component."""

    name: str  # exact registry name (matches InfUMA CLI)
    type: str  # "faiss" | "kvcached"
    device_ids: List[int]
    kv_ipc_name: Optional[str]  # only set for kvcached
    min_guarantee: int
    max_limit: int
    initial_budget: Optional[int] = None  # cached once for cooldown restore
    # User-supplied "experiment baseline". When set, the driver writes this
    # value to the component's SHM total_size before the run starts AND
    # between intervals (cooldown), so every interval starts from the same
    # known state. None = leave the component at whatever SHM currently
    # reports (legacy behavior).
    target_init_budget: Optional[int] = None
    # Bounds are anchored on `initial_budget` (the SHM total_size observed
    # at driver start), not on the registry's max_limit. The registry's
    # max_limit is often equal to the launch-time pool size, which would
    # leave 0 headroom for expand and force every pair into bounds_collapsed.
    # See compute_bounds() for the exact formula.
    floor_factor: float = 0.3      # lower ≈ initial * 0.3
    headroom_factor: float = 1.5   # upper ≈ initial * 1.5

    def shm_aggregate(self) -> Optional[Dict[str, int]]:
        """Return combined {total, used, prealloc, mub} across all device shards.

        - total: sum across devices (each device exposes its per-device budget).
          NOTE: InfUMA writes the SAME total_size to each device's
          SHM (single set_memory_budget call fans out), so per-device total
          values should agree. We read them all and return the min (worst case
          for clamp math) for total + used + prealloc, but aggregate via sum
          for Faiss because C++ reports per-device numbers.
          In practice for single-total-broadcast we use the max of per-device
          total (all equal) and sum of used/prealloc which is what matters.
        - mub: min across devices (INV: writing total above min MUB triggers
          C++ clamp on that device; treat 0 as "unknown" by skipping).
        """
        if self.type == "faiss":
            per_dev = read_faiss_mem(self.device_ids)
            if not per_dev:
                return None
            totals = [v["total"] for v in per_dev.values() if v["total"] > 0]
            useds = [v["used"] for v in per_dev.values()]
            preallocs = [v["prealloc"] for v in per_dev.values()]
            mubs = [v["mub"] for v in per_dev.values() if v["mub"] > 0]
            return {
                # All per-device totals should match; taking max is safe.
                "total": max(totals) if totals else 0,
                # For shrink bounds we care about the sum (budget covers all
                # devices). Using the max guarantees we never shrink below any
                # single device's need.
                "used": max(useds) if useds else 0,
                "prealloc": max(preallocs) if preallocs else 0,
                "mub": min(mubs) if mubs else 0,
            }
        if self.type == "kvcached":
            info = read_kv_mem(self.kv_ipc_name or "")
            if info is None:
                return None
            return info
        raise ValueError(f"unknown component type: {self.type}")


def compute_bounds(ctx: ComponentContext) -> Tuple[int, int, Dict[str, int]]:
    """Return (lower, upper, shm_snapshot). Raises RuntimeError if SHM missing.

    Bounds are anchored on the start-of-run SHM total_size (`initial_budget`),
    NOT on the registry's max_limit. Rationale: if the user starts a service
    with X GB and registers max_limit=X GB (the common quickstart default),
    expand_room would always be 0 → every pair collapses. By stretching the
    upper bound to `initial_budget * headroom_factor` we guarantee real
    expand room.

    Per-component shrink-floor handling:

    * **kvcached**: the connector enforces ``total >= used + prealloc`` and
      raises ``ConnectorError`` otherwise (kvcached_connector.py:206-211).
      So the driver MUST keep ``lower >= used+prealloc + SAFETY_PAD_KV``.

    * **Faiss**: the daemon's coordinated_shrink pipeline is responsible
      for evicting cold lists / migrating to satisfy a new total. There is
      no hard "total >= used+prealloc" invariant on the SHM — and in
      practice Faiss can transiently report ``used+prealloc > total``
      (pinned IVF Oversized lists, per-device max aggregation, in-flight
      shrink). Gating shrinks on ``used+prealloc`` would freeze Faiss in
      "expand-only" mode forever in those states. So we trust the daemon
      here and use the abstract floor (``floor_factor * initial``) only.
      If the daemon physically cannot satisfy the new total it'll return
      ``converged=False`` (soft_success) or stop SHM convergence at the
      pinned-bytes floor — both visible in trace_faiss.jsonl.

    Common ceiling for both: ``initial * headroom_factor``, further capped
    by Faiss MUB.
    """
    snap = ctx.shm_aggregate()
    if snap is None:
        raise RuntimeError(f"[{ctx.name}] SHM not readable — is the service up?")
    used_pre = snap["used"] + snap["prealloc"]

    if ctx.initial_budget and ctx.initial_budget > 0:
        floor = max(ctx.min_guarantee, int(ctx.initial_budget * ctx.floor_factor))
        ceiling = int(ctx.initial_budget * ctx.headroom_factor)
    else:
        floor = ctx.min_guarantee
        ceiling = ctx.max_limit

    if ctx.type == "kvcached":
        # Hard invariant — never go below used+prealloc, plus a small race pad.
        lower = max(floor, used_pre + SAFETY_PAD_KV)
    else:
        # Faiss: trust the daemon to evict; do NOT gate on used+prealloc.
        lower = floor

    upper = ceiling
    if ctx.type == "faiss" and snap["mub"] > 0:
        upper = min(upper, snap["mub"])
    return lower, upper, snap


# --------------------------------------------------------------------------- #
# Paired shrink-expand delta generation
# --------------------------------------------------------------------------- #
#
# Model: two components share a joint budget pool. Each pair moves exactly
# `delta` bytes from the shrinker to the expander — so the aggregate
# allocation is conserved by construction. A pair is legal iff:
#
#   delta <= shrinker.current_total - shrinker.lower_bound
#   delta <= expander.upper_bound - expander.current_total
#
# We draw delta as a percentage of the shrinker's current_total (5-20%),
# then clamp by the shared delta_max. If the clamp would drop delta below
# SHRINK_THRESHOLD_BYTES (noise floor) we treat the pair as saturated.


def compute_pair_delta(
    rng: random.Random,
    shrinker_snap: Dict[str, int],
    shrinker_lower: int,
    expander_snap: Dict[str, int],
    expander_upper: int,
) -> Tuple[int, int, str]:
    """Return (delta_bytes, delta_max, outcome_tag).

    outcome_tag ∈ {"ok", "bounds_collapsed", "bounds_saturated"}.
    delta_bytes is 0 unless outcome is "ok".
    """
    return _compute_pair_delta_raw(
        rng,
        int(shrinker_snap.get("total", 0)),
        shrinker_lower,
        int(expander_snap.get("total", 0)),
        expander_upper,
    )


def _compute_pair_delta_raw(
    rng: random.Random,
    shrinker_current: int,
    shrinker_lower: int,
    expander_current: int,
    expander_upper: int,
) -> Tuple[int, int, str]:
    """Pure version of compute_pair_delta (no SHM dict). Used by simulator."""
    shrinker_room = shrinker_current - shrinker_lower
    expander_room = expander_upper - expander_current

    if shrinker_room <= 0 or expander_room <= 0:
        return 0, max(0, min(shrinker_room, expander_room)), "bounds_collapsed"

    delta_max = min(shrinker_room, expander_room)

    for _ in range(MAX_STEP_RETRIES):
        step = rng.uniform(STEP_FRAC_MIN, STEP_FRAC_MAX)
        cand = int(shrinker_current * step)
        cand = min(cand, delta_max)
        if cand >= SHRINK_THRESHOLD_BYTES:
            return cand, delta_max, "ok"

    return 0, delta_max, "bounds_saturated"


def simulate_trace(
    faiss_total: int, faiss_lower: int, faiss_upper: int,
    kv_total: int, kv_lower: int, kv_upper: int,
    n_pairs: int, rng_state: Any,
) -> Dict[str, Any]:
    """Walk the same RNG / role-alternation as dispatch_pairs to project the
    full trajectory. Used as a pre-flight invariant check and as a sanity
    sample for plan.jsonl. Bounds are assumed static (good approximation
    for short windows; KV's used+prealloc-driven floor can drift slightly).

    Mirrors the role-swap fallback in dispatch_pairs: if the intended
    shrinker has no room and the swap is feasible, the swap is taken.

    rng_state: a `random.Random.getstate()` snapshot so the simulation
    consumes the SAME RNG values the dispatcher will. The simulator's own
    RNG is constructed fresh from this state and does NOT mutate the
    caller's RNG.
    """
    rng = random.Random()
    rng.setstate(rng_state)
    f, k = faiss_total, kv_total
    f_min = f_max = f
    k_min = k_max = k
    shrinker_is_faiss = True
    n_ok = 0
    n_collapsed = 0
    n_saturated = 0
    n_swapped = 0
    violations: List[Dict[str, Any]] = []

    for i in range(max(n_pairs, 0)):
        # Decide roles (mirror dispatch_pairs swap fallback).
        if shrinker_is_faiss:
            sh_total, sh_lower, sh_upper = f, faiss_lower, faiss_upper
            ex_total, ex_lower, ex_upper = k, kv_lower, kv_upper
        else:
            sh_total, sh_lower, sh_upper = k, kv_lower, kv_upper
            ex_total, ex_lower, ex_upper = f, faiss_lower, faiss_upper

        sh_room = sh_total - sh_lower
        ex_room = ex_upper - ex_total
        swapped = False
        if sh_room <= 0 or ex_room <= 0:
            alt_sh_room = ex_total - ex_lower
            alt_ex_room = sh_upper - sh_total
            if alt_sh_room > 0 and alt_ex_room > 0:
                sh_total, ex_total = ex_total, sh_total
                sh_lower, ex_lower = ex_lower, sh_lower
                sh_upper, ex_upper = ex_upper, sh_upper
                shrinker_is_faiss_eff = not shrinker_is_faiss
                swapped = True
                n_swapped += 1
            else:
                shrinker_is_faiss_eff = shrinker_is_faiss
        else:
            shrinker_is_faiss_eff = shrinker_is_faiss

        delta, delta_max, outcome = _compute_pair_delta_raw(
            rng, sh_total, sh_lower, ex_total, ex_upper,
        )
        if outcome != "ok":
            if outcome == "bounds_collapsed":
                n_collapsed += 1
            else:
                n_saturated += 1
            shrinker_is_faiss = not shrinker_is_faiss
            continue
        n_ok += 1

        sh_target = sh_total - delta
        ex_target = ex_total + delta

        # Per-pair invariant check: targets must stay in their respective
        # [lower, upper] window. This is mathematically guaranteed by
        # _compute_pair_delta_raw, but we assert anyway to catch drift /
        # off-by-one regressions.
        if not (sh_lower <= sh_target <= sh_upper):
            violations.append({
                "pair": i + 1, "side": "shrink",
                "target": sh_target, "lower": sh_lower, "upper": sh_upper,
            })
        if not (ex_lower <= ex_target <= ex_upper):
            violations.append({
                "pair": i + 1, "side": "expand",
                "target": ex_target, "lower": ex_lower, "upper": ex_upper,
            })

        if shrinker_is_faiss_eff:
            f, k = sh_target, ex_target
        else:
            k, f = sh_target, ex_target
        f_min = min(f_min, f); f_max = max(f_max, f)
        k_min = min(k_min, k); k_max = max(k_max, k)

        shrinker_is_faiss = not shrinker_is_faiss

    return {
        "n_pairs_simulated": max(n_pairs, 0),
        "n_ok": n_ok,
        "n_collapsed": n_collapsed,
        "n_saturated": n_saturated,
        "n_swapped": n_swapped,
        "faiss_min": f_min, "faiss_max": f_max, "faiss_final": f,
        "kv_min": k_min, "kv_max": k_max, "kv_final": k,
        "faiss_bounds": [faiss_lower, faiss_upper],
        "kv_bounds": [kv_lower, kv_upper],
        "violations": violations,
    }


# --------------------------------------------------------------------------- #
# Trace writers
# --------------------------------------------------------------------------- #

class JsonlWriter:
    def __init__(self, path: Path):
        self._path = path
        self._fh = path.open("a", buffering=1)  # line-buffered

    def write(self, obj: Dict[str, Any]) -> None:
        self._fh.write(json.dumps(obj, default=str) + "\n")

    def close(self) -> None:
        try:
            self._fh.flush()
            self._fh.close()
        except Exception:
            pass


# --------------------------------------------------------------------------- #
# Paired dispatcher
# --------------------------------------------------------------------------- #

def _zero_stats() -> Dict[str, int]:
    return {
        "commands_attempted": 0,
        "hard_success": 0,
        "soft_success": 0,
        "reject_legal": 0,
        "reject_bug": 0,
        "bounds_collapsed": 0,
        "bounds_saturated": 0,
    }


def _classify_exception(exc: BaseException) -> str:
    err_s = str(exc).lower()
    if ("invariant" in err_s) or ("used_size" in err_s) \
            or ("used" in err_s and "prealloc" in err_s):
        return "reject_legal"
    return "reject_bug"


async def _execute_one(
    client: InfUMAClient,
    executor: concurrent.futures.Executor,
    ctx: ComponentContext,
    target: int,
    role: str,
    pair_seq: int,
    delta: int,
    snap_before: Dict[str, int],
    lower: int,
    upper: int,
    trace_writer: JsonlWriter,
    stats: Dict[str, int],
    latencies_ms: List[float],
) -> Tuple[bool, str]:
    """Run one set_memory_budget call and record the trace line.

    Returns (success_for_pair_accounting, bucket_tag). success_for_pair_accounting
    is True for hard/soft success; False for reject_legal/reject_bug.
    """
    loop = asyncio.get_running_loop()
    stats["commands_attempted"] += 1
    t_send_ns = time.monotonic_ns()
    t_send_wall = datetime.now().isoformat()

    cur_total = snap_before.get("total", 0) or 0
    logger.info(
        "  pair=%d %-6s %-30s  %.2f → %.2f GiB (Δ=%.0f MiB)  in flight…",
        pair_seq, role, ctx.name[:30],
        cur_total / GiB, target / GiB, (target - cur_total) / MiB,
    )

    cli_status: Dict[str, Any] = {"success": False, "converged": False, "raw": None}
    err: Optional[str] = None
    bucket: str

    try:
        res = await loop.run_in_executor(
            executor, client.set_memory_budget, ctx.name, int(target),
        )
        t_recv_ns = time.monotonic_ns()
        latency_ms = (t_recv_ns - t_send_ns) / 1e6
        success = bool(res.get("success", False))
        converged = bool(res.get("converged", True))
        cli_status = {"success": success, "converged": converged, "raw": res}
        if success and converged:
            bucket = "hard_success"
        elif success and not converged:
            bucket = "soft_success"
        else:
            bucket = "reject_bug"
    except Exception as exc:
        t_recv_ns = time.monotonic_ns()
        latency_ms = (t_recv_ns - t_send_ns) / 1e6
        err = repr(exc)
        bucket = _classify_exception(exc)

    latencies_ms.append(latency_ms)
    stats[bucket] += 1
    pair_ok = bucket in ("hard_success", "soft_success")
    logger.info(
        "  pair=%d %-6s %-30s  %s in %.1f ms%s",
        pair_seq, role, ctx.name[:30], bucket, latency_ms,
        f"  err={err}" if err else "",
    )

    snap_after: Optional[Dict[str, int]] = None
    try:
        snap_after = ctx.shm_aggregate()
    except Exception:
        pass

    trace_writer.write({
        "pair_seq": pair_seq,
        "role": role,  # "shrink" | "expand"
        "delta_bytes": delta,
        "ts_wall_send": t_send_wall,
        "ts_wall_recv": datetime.now().isoformat(),
        "component": ctx.name,
        "current_budget": snap_before.get("total"),
        "target": target,
        "lower": lower,
        "upper": upper,
        "latency_ms": round(latency_ms, 3),
        "bucket": bucket,
        "cli": cli_status,
        "error": err,
        "snap_before": snap_before,
        "snap_after": snap_after,
    })
    return pair_ok, bucket


async def dispatch_pairs(
    client: InfUMAClient,
    executor: concurrent.futures.Executor,
    rng: random.Random,
    faiss_ctx: ComponentContext,
    kv_ctx: ComponentContext,
    interval_s: float,
    duration_s: float,
    plan_writer: JsonlWriter,
    trace_faiss: JsonlWriter,
    trace_kv: JsonlWriter,
) -> Dict[str, Any]:
    """Paired shrink-expand dispatcher.

    Each tick produces one pair (shrink A by delta, expand B by the same delta).
    A and B are always different components. The shrinker role ALTERNATES
    between pairs so each component is stressed in both directions:

        pair 1: faiss shrink ←→ kvcached expand
        pair 2: kvcached shrink ←→ faiss expand
        pair 3: faiss shrink ←→ kvcached expand
        ...

    The very first pair follows the user's "shrink then expand" rule — shrink
    is issued first, then expand (within the same pair). Between the two
    writes we do NOT sleep, so the joint budget is briefly net-negative for
    a few milliseconds; this is exactly the case we want to observe.
    """
    stats_faiss = _zero_stats()
    stats_kv = _zero_stats()
    latencies_faiss: List[float] = []
    latencies_kv: List[float] = []
    pair_outcomes: Dict[str, int] = {
        "ok": 0,
        "bounds_collapsed": 0,
        "bounds_saturated": 0,
        "paired_both_success": 0,
        "paired_shrink_only": 0,
        "paired_expand_only": 0,
        "paired_neither": 0,
        # "overrun": a pair took >= interval_s wall-clock to finish, so the
        # next pair started immediately without sleep (the requested switch
        # rate could not be sustained).
        "overrun": 0,
        # "role_swapped": the intended shrinker had no room (used+pre > total
        # on Faiss is a typical case), so we swapped roles for this pair to
        # keep it productive. Counts as ok in pair_outcomes["ok"] but is
        # tracked separately so an asymmetric run is visible in the report.
        "role_swapped": 0,
        # "invariant_violation": runtime guard — if a generated target ever
        # falls outside [lower, upper] (which the math should prevent), the
        # command is REFUSED and counted here. Any non-zero value is a bug.
        "invariant_violation": 0,
    }
    pair_wall_ms: List[float] = []  # per-pair wall-clock (shrink+expand)

    loop = asyncio.get_running_loop()
    t_start = loop.time()
    deadline = t_start + duration_s
    pair_seq = 0
    shrinker_is_faiss = True  # alternates after each pair

    def _pick_sides() -> Tuple[
        ComponentContext, ComponentContext,
        JsonlWriter, JsonlWriter,
        Dict[str, int], Dict[str, int],
        List[float], List[float],
    ]:
        if shrinker_is_faiss:
            return (faiss_ctx, kv_ctx,
                    trace_faiss, trace_kv,
                    stats_faiss, stats_kv,
                    latencies_faiss, latencies_kv)
        return (kv_ctx, faiss_ctx,
                trace_kv, trace_faiss,
                stats_kv, stats_faiss,
                latencies_kv, latencies_faiss)

    # Pair-to-pair wall-clock cadence. The N-th pair STARTS at
    # t_start + N * interval_s (loop-clock). If a pair takes longer than
    # interval_s to finish we record an "overrun" and start the next pair
    # immediately — we never accumulate delay so the sustained switch rate
    # is a faithful reflection of what the system could actually deliver.
    # Exit when EITHER the schedule clock OR the wall clock hits the
    # requested duration, so "5 min @ 2s cadence" is bounded at 5 min
    # wall-time even under heavy overrun.
    logger.info(
        "dispatch_pairs: cadence=%.2fs duration=%.0fs target_pairs≈%d (target rate %.2f/s)",
        interval_s, duration_s, int(duration_s / interval_s) if interval_s > 0 else 0,
        1.0 / interval_s if interval_s > 0 else 0.0,
    )

    # Pre-flight: simulate the entire planned trace with the same seed and
    # the same role-swap rules. Tells the user (a) projected min/max per
    # component, (b) whether any pair would violate [lower, upper], (c)
    # how many pairs of each outcome to expect.
    try:
        f_l, f_u, f_snap0 = compute_bounds(faiss_ctx)
        k_l, k_u, k_snap0 = compute_bounds(kv_ctx)
        n_pairs_target = int(duration_s / interval_s) + 1 if interval_s > 0 else 0
        sim = simulate_trace(
            faiss_total=int(f_snap0.get("total", 0)),
            faiss_lower=f_l, faiss_upper=f_u,
            kv_total=int(k_snap0.get("total", 0)),
            kv_lower=k_l, kv_upper=k_u,
            n_pairs=n_pairs_target,
            rng_state=rng.getstate(),
        )
        logger.info(
            "[pre-flight] %d pairs simulated  ok=%d collapsed=%d saturated=%d swapped=%d",
            sim["n_pairs_simulated"], sim["n_ok"], sim["n_collapsed"],
            sim["n_saturated"], sim["n_swapped"],
        )
        logger.info(
            "[pre-flight] faiss trajectory [%.2f, %.2f] GiB (bounds [%.2f, %.2f])",
            sim["faiss_min"] / GiB, sim["faiss_max"] / GiB,
            f_l / GiB, f_u / GiB,
        )
        logger.info(
            "[pre-flight] kv    trajectory [%.2f, %.2f] GiB (bounds [%.2f, %.2f])",
            sim["kv_min"] / GiB, sim["kv_max"] / GiB,
            k_l / GiB, k_u / GiB,
        )
        if sim["violations"]:
            logger.error(
                "[pre-flight] %d projected invariant violation(s)! First: %s",
                len(sim["violations"]), sim["violations"][0],
            )
        # Pin the simulation report to plan.jsonl as the FIRST record so
        # post-mortem analyzers can compare projection vs actual.
        plan_writer.write({
            "kind": "pre_flight",
            "ts_wall": datetime.now().isoformat(),
            "interval_s": interval_s,
            "duration_s": duration_s,
            "n_pairs_target": n_pairs_target,
            "faiss_initial": int(f_snap0.get("total", 0)),
            "faiss_bounds": [f_l, f_u],
            "kv_initial": int(k_snap0.get("total", 0)),
            "kv_bounds": [k_l, k_u],
            "sim": sim,
        })
    except Exception as e:
        logger.warning("[pre-flight] simulation skipped: %s", e)

    next_pair_start = t_start
    while next_pair_start < deadline and loop.time() < deadline:
        # Align to the scheduled start (no-op if we're already behind).
        now = loop.time()
        if next_pair_start > now:
            try:
                await asyncio.sleep(next_pair_start - now)
            except asyncio.CancelledError:
                raise
        # Re-check wall deadline after the potential sleep.
        if loop.time() >= deadline:
            break

        pair_seq += 1
        pair_t0 = loop.time()
        pair_ts_wall = datetime.now().isoformat()
        sh_ctx, ex_ctx, sh_trace, ex_trace, sh_stats, ex_stats, sh_lat, ex_lat = _pick_sides()

        # Read bounds for both sides as close together as possible.
        try:
            sh_lower, sh_upper, sh_snap = compute_bounds(sh_ctx)
            ex_lower, ex_upper, ex_snap = compute_bounds(ex_ctx)
            bounds_ok = True
        except RuntimeError as e:
            logger.warning("[pair=%d] bounds failed: %s", pair_seq, e)
            bounds_ok = False
            sh_lower = sh_upper = ex_lower = ex_upper = 0
            sh_snap = ex_snap = {}

        if not bounds_ok:
            plan_writer.write({
                "pair_seq": pair_seq,
                "ts_wall": pair_ts_wall,
                "shrinker": sh_ctx.name,
                "expander": ex_ctx.name,
                "outcome": "bounds_collapsed",
                "reason": "shm_read_failed",
            })
            pair_outcomes["bounds_collapsed"] += 1
            sh_stats["bounds_collapsed"] += 1
            ex_stats["bounds_collapsed"] += 1
            shrinker_is_faiss = not shrinker_is_faiss
            next_pair_start += interval_s
            continue

        # Role-swap fallback: if the intended shrinker has no shrink room
        # (e.g. Faiss reports used+pre > total because of pinned IVF lists
        # or transient C++ accounting drift), AND the other component CAN
        # shrink while this side can expand, swap roles for this pair. The
        # alternation flag is still flipped at end of pair, so a transient
        # one-sided imbalance doesn't permanently bias the test. We track
        # the swap as "role_swapped" so a persistent imbalance is visible
        # in summary.md.
        sh_room = (sh_snap.get("total", 0) or 0) - sh_lower
        ex_room = ex_upper - (ex_snap.get("total", 0) or 0)
        role_was_swapped = False
        if (sh_room <= 0 or ex_room <= 0):
            alt_sh_room = (ex_snap.get("total", 0) or 0) - ex_lower
            alt_ex_room = sh_upper - (sh_snap.get("total", 0) or 0)
            if alt_sh_room > 0 and alt_ex_room > 0:
                logger.info(
                    "pair=%d intended ↓%s blocked (shrink_room=%+.2fG, expand_room=%+.2fG); "
                    "swapping roles",
                    pair_seq, sh_ctx.name[:30], sh_room / GiB, ex_room / GiB,
                )
                # Swap everything: ctx, trace writer, stats dict, latencies, bounds, snap.
                sh_ctx, ex_ctx = ex_ctx, sh_ctx
                sh_trace, ex_trace = ex_trace, sh_trace
                sh_stats, ex_stats = ex_stats, sh_stats
                sh_lat, ex_lat = ex_lat, sh_lat
                sh_lower, ex_lower = ex_lower, sh_lower
                sh_upper, ex_upper = ex_upper, sh_upper
                sh_snap, ex_snap = ex_snap, sh_snap
                role_was_swapped = True
                pair_outcomes["role_swapped"] += 1

        delta, delta_max, outcome = compute_pair_delta(
            rng, sh_snap, sh_lower, ex_snap, ex_upper,
        )

        plan_writer.write({
            "pair_seq": pair_seq,
            "ts_wall": pair_ts_wall,
            "shrinker": sh_ctx.name,
            "expander": ex_ctx.name,
            "role_swapped": role_was_swapped,
            "delta_max": delta_max,
            "delta": delta,
            "outcome": outcome,
            "shrink_side": {
                "component": sh_ctx.name,
                "current": sh_snap.get("total"),
                "target": (sh_snap.get("total", 0) - delta) if outcome == "ok" else None,
                "lower": sh_lower,
                "upper": sh_upper,
                "snap": sh_snap,
            },
            "expand_side": {
                "component": ex_ctx.name,
                "current": ex_snap.get("total"),
                "target": (ex_snap.get("total", 0) + delta) if outcome == "ok" else None,
                "lower": ex_lower,
                "upper": ex_upper,
                "snap": ex_snap,
            },
        })

        if outcome != "ok":
            sh_room = (sh_snap.get("total", 0) or 0) - sh_lower
            ex_room = ex_upper - (ex_snap.get("total", 0) or 0)
            logger.info(
                "pair=%d %s outcome=%s",
                pair_seq, "↓" + sh_ctx.name[:18] + " ↑" + ex_ctx.name[:18], outcome,
            )
            logger.info(
                "        shrinker=%s  total=%.2fG used+pre=%.2fG  lower=%.2fG  shrink_room=%+.2fG",
                sh_ctx.name[:30],
                (sh_snap.get("total", 0) or 0) / GiB,
                ((sh_snap.get("used", 0) or 0) + (sh_snap.get("prealloc", 0) or 0)) / GiB,
                sh_lower / GiB, sh_room / GiB,
            )
            logger.info(
                "        expander=%s  total=%.2fG max_lim=%.2fG  upper=%.2fG  expand_room=%+.2fG  mub=%.2fG",
                ex_ctx.name[:30],
                (ex_snap.get("total", 0) or 0) / GiB,
                ex_ctx.max_limit / GiB,
                ex_upper / GiB, ex_room / GiB,
                (ex_snap.get("mub", 0) or 0) / GiB,
            )
            pair_outcomes[outcome] += 1
            sh_stats[outcome] += 1
            ex_stats[outcome] += 1
            shrinker_is_faiss = not shrinker_is_faiss
            next_pair_start += interval_s
            continue

        pair_outcomes["ok"] += 1
        sh_target = int(sh_snap["total"]) - delta
        ex_target = int(ex_snap["total"]) + delta

        # Runtime invariant: the math in compute_pair_delta should already
        # guarantee both targets stay in their respective windows, but we
        # explicitly assert here so any future regression is loudly visible
        # AND the offending pair never reaches the daemon.
        sh_violation = not (sh_lower <= sh_target <= sh_upper)
        ex_violation = not (ex_lower <= ex_target <= ex_upper)
        if sh_violation or ex_violation:
            logger.error(
                "INVARIANT VIOLATION pair=%d  shrink=%d in [%d,%d] (%s)  "
                "expand=%d in [%d,%d] (%s)  — REFUSING to send commands",
                pair_seq,
                sh_target, sh_lower, sh_upper, "BAD" if sh_violation else "ok",
                ex_target, ex_lower, ex_upper, "BAD" if ex_violation else "ok",
            )
            pair_outcomes["invariant_violation"] += 1
            # Don't double-count as ok.
            pair_outcomes["ok"] -= 1
            shrinker_is_faiss = not shrinker_is_faiss
            next_pair_start += interval_s
            continue

        logger.info(
            "pair=%d shrinker=%s expander=%s  delta=%.0f MiB",
            pair_seq, sh_ctx.name[:30], ex_ctx.name[:30], delta / MiB,
        )

        # Shrink FIRST, expand SECOND — preserves the "先缩容再扩容" rule
        # within each pair.
        sh_ok, _ = await _execute_one(
            client, executor, sh_ctx, sh_target, "shrink",
            pair_seq, delta, sh_snap, sh_lower, sh_upper,
            sh_trace, sh_stats, sh_lat,
        )
        ex_ok, _ = await _execute_one(
            client, executor, ex_ctx, ex_target, "expand",
            pair_seq, delta, ex_snap, ex_lower, ex_upper,
            ex_trace, ex_stats, ex_lat,
        )
        if sh_ok and ex_ok:
            pair_outcomes["paired_both_success"] += 1
        elif sh_ok and not ex_ok:
            pair_outcomes["paired_shrink_only"] += 1
        elif not sh_ok and ex_ok:
            pair_outcomes["paired_expand_only"] += 1
        else:
            pair_outcomes["paired_neither"] += 1

        pair_wall_s = loop.time() - pair_t0
        pair_wall_ms.append(pair_wall_s * 1000.0)
        if pair_wall_s >= interval_s:
            pair_outcomes["overrun"] += 1
            logger.warning(
                "[pair=%d] overrun: took %.3fs > interval %.3fs — switch "
                "rate target not met; next pair starts immediately.",
                pair_seq, pair_wall_s, interval_s,
            )

        shrinker_is_faiss = not shrinker_is_faiss
        next_pair_start += interval_s

    def _finalize(stats: Dict[str, int], lat: List[float]) -> None:
        if lat:
            stats["latency_ms_p50"] = statistics.median(lat)
            if len(lat) >= 2:
                stats["latency_ms_p99"] = statistics.quantiles(lat, n=100)[98]
            else:
                stats["latency_ms_p99"] = lat[0]
            stats["latency_ms_max"] = max(lat)

    _finalize(stats_faiss, latencies_faiss)
    _finalize(stats_kv, latencies_kv)

    wall_elapsed_s = loop.time() - t_start

    pair_timing: Dict[str, float] = {}
    if pair_wall_ms:
        pair_timing["pair_wall_ms_p50"] = statistics.median(pair_wall_ms)
        if len(pair_wall_ms) >= 2:
            pair_timing["pair_wall_ms_p99"] = statistics.quantiles(pair_wall_ms, n=100)[98]
        else:
            pair_timing["pair_wall_ms_p99"] = pair_wall_ms[0]
        pair_timing["pair_wall_ms_max"] = max(pair_wall_ms)

    return {
        "faiss": stats_faiss,
        "kvcached": stats_kv,
        "pair_outcomes": pair_outcomes,
        "pairs_total": pair_seq,
        "pair_timing": pair_timing,
        "requested_cadence_s": interval_s,
        "wall_elapsed_s": wall_elapsed_s,
    }


# --------------------------------------------------------------------------- #
# Memory sampler (background)
# --------------------------------------------------------------------------- #

async def mem_sampler(
    faiss_ctx: ComponentContext,
    kv_ctx: ComponentContext,
    interval_s: float,
    writer: JsonlWriter,
    stop_event: asyncio.Event,
) -> None:
    while not stop_event.is_set():
        now = datetime.now().isoformat()
        sample: Dict[str, Any] = {"ts_wall": now}
        try:
            sample["faiss"] = faiss_ctx.shm_aggregate()
        except Exception as e:
            sample["faiss"] = None
            sample["faiss_err"] = repr(e)
        try:
            sample["kv"] = kv_ctx.shm_aggregate()
        except Exception as e:
            sample["kv"] = None
            sample["kv_err"] = repr(e)
        writer.write(sample)
        try:
            await asyncio.wait_for(stop_event.wait(), timeout=interval_s)
        except asyncio.TimeoutError:
            continue


# --------------------------------------------------------------------------- #
# Interval driver
# --------------------------------------------------------------------------- #

async def run_interval(
    client: InfUMAClient,
    executor: concurrent.futures.Executor,
    faiss_ctx: ComponentContext,
    kv_ctx: ComponentContext,
    interval_s: float,
    duration_s: float,
    interval_dir: Path,
    seed: int,
) -> Dict[str, Any]:
    """Run a single (interval, duration) window. Returns summary dict."""
    interval_dir.mkdir(parents=True, exist_ok=True)

    plan_writer = JsonlWriter(interval_dir / "plan.jsonl")
    mem_writer = JsonlWriter(interval_dir / "mem_timeseries.jsonl")
    trace_faiss = JsonlWriter(interval_dir / "trace_faiss.jsonl")
    trace_kv = JsonlWriter(interval_dir / "trace_kvcached.jsonl")

    # Single RNG stream for the paired dispatcher — all deltas come from here.
    rng = random.Random(seed)

    stop = asyncio.Event()
    sampler_task = asyncio.create_task(
        mem_sampler(faiss_ctx, kv_ctx, MEM_SAMPLE_INTERVAL_S, mem_writer, stop)
    )

    try:
        dispatch_result = await dispatch_pairs(
            client, executor, rng,
            faiss_ctx, kv_ctx,
            interval_s, duration_s,
            plan_writer, trace_faiss, trace_kv,
        )
    finally:
        stop.set()
        try:
            await asyncio.wait_for(sampler_task, timeout=2.0)
        except (asyncio.TimeoutError, asyncio.CancelledError):
            sampler_task.cancel()
        plan_writer.close()
        trace_faiss.close()
        trace_kv.close()
        mem_writer.close()

    # Scaling log snapshot for this interval (since-filter: window start).
    scaling_log: List[Dict[str, Any]] = []
    try:
        scaling_log = client.get_scaling_log(limit=100000)
    except Exception as e:
        logger.warning("scaling log fetch failed: %s", e)
    (interval_dir / "scaling_log.json").write_text(
        json.dumps(scaling_log, indent=2, default=str)
    )

    summary = {
        "interval_s": interval_s,
        "duration_s": duration_s,
        "wall_elapsed_s": dispatch_result.get("wall_elapsed_s", duration_s),
        "pairs_total": dispatch_result["pairs_total"],
        "pair_outcomes": dispatch_result["pair_outcomes"],
        "pair_timing": dispatch_result.get("pair_timing", {}),
        "requested_cadence_s": dispatch_result.get("requested_cadence_s", interval_s),
        "faiss": dispatch_result["faiss"],
        "kvcached": dispatch_result["kvcached"],
    }
    _write_summary_md(interval_dir / "summary.md", summary)
    return summary


def _write_summary_md(path: Path, summary: Dict[str, Any]) -> None:
    lines: List[str] = []
    iv = summary['interval_s']
    dur = summary['duration_s']
    wall = summary.get('wall_elapsed_s', dur) or dur
    lines.append(f"# Cadence {iv}s/pair — target switch rate {1.0/iv:.2f}/s\n")
    lines.append(f"- Requested duration: **{dur:.0f} s**")
    lines.append(f"- Wall elapsed    : **{wall:.1f} s**")
    lines.append(f"- Pairs attempted : **{summary.get('pairs_total', 0)}**")
    lines.append(f"- Achieved rate   : **{summary.get('pairs_total', 0) / wall:.3f} pair/s**")
    pt = summary.get("pair_timing") or {}
    if pt:
        lines.append(
            "- Pair wall time (shrink+expand): "
            f"p50 **{pt.get('pair_wall_ms_p50', 0):.1f} ms**, "
            f"p99 **{pt.get('pair_wall_ms_p99', 0):.1f} ms**, "
            f"max **{pt.get('pair_wall_ms_max', 0):.1f} ms**"
        )
    lines.append("")
    po = summary.get("pair_outcomes", {})
    if po:
        lines.append("## Pair outcomes\n")
        for k in ("ok", "bounds_collapsed", "bounds_saturated",
                 "paired_both_success", "paired_shrink_only",
                 "paired_expand_only", "paired_neither", "overrun",
                 "role_swapped", "invariant_violation"):
            lines.append(f"- {k}: **{po.get(k, 0)}**")
        lines.append("")
    for label, stats in [("Faiss", summary["faiss"]), ("KVCached", summary["kvcached"])]:
        lines.append(f"## {label}\n")
        total = stats.get("commands_attempted", 0)
        lines.append(f"- Commands attempted: **{total}**")
        for k in ("hard_success", "soft_success", "reject_legal", "reject_bug",
                 "bounds_collapsed", "bounds_saturated"):
            v = stats.get(k, 0)
            pct = (v / total * 100.0) if total else 0.0
            lines.append(f"- {k}: **{v}**  ({pct:.1f}%)")
        for k in ("latency_ms_p50", "latency_ms_p99", "latency_ms_max"):
            if k in stats:
                lines.append(f"- {k}: **{stats[k]:.2f} ms**")
        lines.append("")
    path.write_text("\n".join(lines))


# --------------------------------------------------------------------------- #
# Component discovery
# --------------------------------------------------------------------------- #

def build_context(
    client: InfUMAClient,
    name: str,
    want_type: str,
    faiss_devices: Optional[List[int]],
    kv_ipc: Optional[str],
    floor_factor: float,
    headroom_factor: float,
) -> ComponentContext:
    comps = client.list_components()
    match = next((c for c in comps if c["name"] == name), None)
    if match is None:
        names = [c["name"] for c in comps]
        raise SystemExit(
            f"Component '{name}' not registered. Known: {names}"
        )
    if match["type"] != want_type:
        raise SystemExit(
            f"Component '{name}' registered as type={match['type']}, wanted {want_type}"
        )
    min_g = int(match.get("min_guarantee") or 0)
    max_l = match.get("max_limit")
    # max_limit is now a soft fallback only (used when initial_budget can't
    # be read). It's still required by the registry but doesn't cap the
    # stress driver under normal conditions — see compute_bounds().
    if max_l is None:
        max_l = 0
    max_l = int(max_l)
    return ComponentContext(
        name=name,
        type=want_type,
        device_ids=list(faiss_devices or []),
        kv_ipc_name=kv_ipc,
        min_guarantee=min_g,
        max_limit=max_l,
        floor_factor=floor_factor,
        headroom_factor=headroom_factor,
    )


# --------------------------------------------------------------------------- #
# Cleanup / restore
# --------------------------------------------------------------------------- #

_SIZE_MULTIPLIERS = {
    "TB": 1024**4, "T": 1024**4,
    "GB": 1024**3, "G": 1024**3,
    "MB": 1024**2, "M": 1024**2,
    "KB": 1024,    "K": 1024,
    "B": 1,
}


def parse_size_to_bytes(s: str) -> int:
    """Parse '8GB' / '512MB' / '1234567' → bytes. Raises ValueError on bad input."""
    s = s.strip().upper()
    if not s:
        raise ValueError("empty size")
    for suffix in sorted(_SIZE_MULTIPLIERS.keys(), key=len, reverse=True):
        if s.endswith(suffix):
            num = s[: -len(suffix)].strip()
            return int(float(num) * _SIZE_MULTIPLIERS[suffix])
    return int(s)


def reset_to_init_budget(
    client: InfUMAClient,
    ctx: ComponentContext,
    label: str,
    timeout_s: float = 15.0,
    tolerance_bytes: int = 64 * MiB,
) -> Optional[int]:
    """Write `ctx.target_init_budget` to SHM and poll until it converges.

    Returns the SHM total observed after convergence (or None on failure).
    Never raises — logs warnings and returns None so the caller can decide
    whether to abort.
    """
    target = ctx.target_init_budget
    if not target:
        return None
    try:
        res = client.set_memory_budget(ctx.name, int(target))
    except Exception as e:
        logger.warning("[%s %s] reset set_memory_budget failed: %s",
                       label, ctx.name, e)
        return None
    logger.info("[%s %s] reset → %.2f GiB (cli=%s)",
                label, ctx.name, target / GiB, res)
    deadline = time.monotonic() + timeout_s
    last_total: Optional[int] = None
    while time.monotonic() < deadline:
        try:
            snap = ctx.shm_aggregate()
        except Exception:
            snap = None
        if snap is not None:
            last_total = int(snap.get("total", 0) or 0)
            if abs(last_total - target) <= tolerance_bytes:
                logger.info("[%s %s] reset converged: total=%.2f GiB (target %.2f GiB)",
                            label, ctx.name, last_total / GiB, target / GiB)
                return last_total
        time.sleep(0.2)
    logger.warning(
        "[%s %s] reset did NOT converge within %.1fs: last_total=%s, target=%.2f GiB. "
        "Continuing anyway with current SHM state.",
        label, ctx.name, timeout_s,
        f"{last_total / GiB:.2f} GiB" if last_total is not None else "n/a",
        target / GiB,
    )
    return last_total


def restore_midpoint(
    client: InfUMAClient,
    ctx: ComponentContext,
    label: str,
) -> Optional[int]:
    """Cooldown restore. Prefers ctx.target_init_budget; falls back to bounds midpoint."""
    if ctx.target_init_budget:
        return reset_to_init_budget(client, ctx, label)
    try:
        lower, upper, _ = compute_bounds(ctx)
    except Exception as e:
        logger.warning("[%s %s] bounds read failed during restore: %s", label, ctx.name, e)
        return None
    if lower > upper:
        logger.warning("[%s %s] bounds collapsed during restore; skipping.", label, ctx.name)
        return None
    mid = (lower + upper) // 2
    try:
        res = client.set_memory_budget(ctx.name, mid)
        logger.info("[%s %s] restored to %d bytes (%.2f GiB): %s",
                    label, ctx.name, mid, mid / GiB, res)
        return mid
    except Exception as e:
        logger.warning("[%s %s] restore set_memory_budget failed: %s",
                       label, ctx.name, e)
        return None


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #

def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", default="/tmp/infuma/infuma.sock")
    p.add_argument("--faiss-name", required=True)
    p.add_argument("--kv-name", required=True)
    p.add_argument("--faiss-devices", required=True,
                   help="comma-separated GPU IDs, e.g. 2,3")
    p.add_argument("--kv-ipc", required=True,
                   help="kvcached IPC name, e.g. kvcached_SGLang_12345")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--intervals", default="10,8,6,4,2",
                   help="comma-separated seconds")
    p.add_argument("--duration", type=int, default=300,
                   help="per-interval duration in seconds")
    p.add_argument("--cooldown", type=float, default=COOLDOWN_BETWEEN_INTERVALS_S,
                   help="cooldown seconds between intervals")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--log-level", default="INFO")
    p.add_argument("--floor-factor", type=float, default=0.3,
                   help="Lower bound = max(min_guarantee, initial_budget * floor_factor). "
                        "Default 0.3 means shrink can go down to 30%% of the launch-time budget.")
    p.add_argument("--headroom-factor", type=float, default=1.5,
                   help="Upper bound = initial_budget * headroom_factor. Default 1.5 means "
                        "expand can go up to 150%% of the launch-time budget. Faiss is also "
                        "clamped at MUB (C++ physical upper bound).")
    p.add_argument("--faiss-init-budget", default="",
                   help="Reset Faiss budget to this size (e.g. '20GB') before the run "
                        "and at every cooldown. Empty (default) = leave at current SHM value.")
    p.add_argument("--kv-init-budget", default="",
                   help="Reset KVCached budget to this size before the run and at every "
                        "cooldown. Empty (default) = leave at current SHM value.")
    p.add_argument("--reset-timeout-s", type=float, default=15.0,
                   help="Seconds to wait for SHM to converge after a reset write.")
    args = p.parse_args()

    if args.floor_factor <= 0 or args.floor_factor >= 1.0:
        raise SystemExit("--floor-factor must be in (0, 1)")
    if args.headroom_factor <= 1.0:
        raise SystemExit("--headroom-factor must be > 1.0 (else expand has no room)")

    faiss_init_bytes: Optional[int] = None
    kv_init_bytes: Optional[int] = None
    if args.faiss_init_budget:
        try:
            faiss_init_bytes = parse_size_to_bytes(args.faiss_init_budget)
        except Exception as e:
            raise SystemExit(f"--faiss-init-budget invalid: {e}")
    if args.kv_init_budget:
        try:
            kv_init_bytes = parse_size_to_bytes(args.kv_init_budget)
        except Exception as e:
            raise SystemExit(f"--kv-init-budget invalid: {e}")

    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO),
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    intervals = [float(x) for x in args.intervals.split(",") if x.strip()]
    if not intervals:
        raise SystemExit("--intervals must list at least one value")

    client = InfUMAClient(args.socket)
    # Fail fast if daemon is not up.
    try:
        client.daemon_status()
    except Exception as e:
        raise SystemExit(f"InfUMA daemon not reachable at {args.socket}: {e}")

    faiss_ctx = build_context(
        client, args.faiss_name, "faiss",
        [int(x) for x in args.faiss_devices.split(",") if x.strip()],
        None,
        floor_factor=args.floor_factor,
        headroom_factor=args.headroom_factor,
    )
    kv_ctx = build_context(
        client, args.kv_name, "kvcached",
        None,
        args.kv_ipc,
        floor_factor=args.floor_factor,
        headroom_factor=args.headroom_factor,
    )

    # Stash user-supplied target init budgets (None = will be filled in
    # below from the live SHM, so every interval still gets a reset).
    faiss_ctx.target_init_budget = faiss_init_bytes
    kv_ctx.target_init_budget = kv_init_bytes

    # Phase 1: optional pre-run reset to user-specified init budgets. We do
    # this BEFORE reading initial_budget so the bounds in compute_bounds()
    # are anchored on the user's chosen starting point, not the launch-time
    # SHM. (For users who didn't pass --*-init-budget, this is a no-op and
    # initial_budget is read straight from launch-time SHM.)
    if faiss_ctx.target_init_budget:
        logger.info("[reset-pre-run] resetting faiss budget to %.2f GiB before run …",
                    faiss_ctx.target_init_budget / GiB)
        reset_to_init_budget(client, faiss_ctx, "pre-run", timeout_s=args.reset_timeout_s)
    if kv_ctx.target_init_budget:
        logger.info("[reset-pre-run] resetting kvcached budget to %.2f GiB before run …",
                    kv_ctx.target_init_budget / GiB)
        reset_to_init_budget(client, kv_ctx, "pre-run", timeout_s=args.reset_timeout_s)

    # Phase 2: read SHM to capture initial_budget. If reset was issued and
    # converged, this reads the user-specified value back. If reset was
    # skipped or didn't converge, falls back to the live SHM value.
    for ctx in (faiss_ctx, kv_ctx):
        snap = ctx.shm_aggregate()
        if snap is not None:
            ctx.initial_budget = int(snap["total"])
            logger.info(
                "[init] %-30s initial_budget=%.2f GiB  used+pre=%.2f GiB  "
                "→ stress range = [%.2f, %.2f] GiB (factors %.2f / %.2f)",
                ctx.name[:30],
                ctx.initial_budget / GiB,
                ((snap.get("used", 0) or 0) + (snap.get("prealloc", 0) or 0)) / GiB,
                ctx.initial_budget * ctx.floor_factor / GiB,
                ctx.initial_budget * ctx.headroom_factor / GiB,
                ctx.floor_factor, ctx.headroom_factor,
            )
        else:
            logger.warning(
                "[init] %s: cannot read SHM — falling back to registry "
                "[min_guarantee=%.2f GiB, max_limit=%.2f GiB]",
                ctx.name, ctx.min_guarantee / GiB, ctx.max_limit / GiB,
            )

    # Phase 3: lock in target_init_budget so EVERY interval resets to it.
    # If the user passed --faiss-init-budget / --kv-init-budget, that value
    # is already in target_init_budget. Otherwise we adopt the SHM value
    # observed at startup, so each interval still gets a deterministic
    # reset point (instead of drifting between intervals).
    for ctx in (faiss_ctx, kv_ctx):
        if not ctx.target_init_budget and ctx.initial_budget:
            ctx.target_init_budget = ctx.initial_budget
            logger.info(
                "[init] %-30s no explicit init budget; pinning reset target "
                "to launch-time SHM total %.2f GiB",
                ctx.name[:30], ctx.target_init_budget / GiB,
            )

    # Write top-level config.
    (out_dir / "config.json").write_text(json.dumps({
        "socket": args.socket,
        "faiss": {
            "name": faiss_ctx.name,
            "device_ids": faiss_ctx.device_ids,
            "min_guarantee": faiss_ctx.min_guarantee,
            "max_limit": faiss_ctx.max_limit,
            "target_init_budget": faiss_ctx.target_init_budget,
            "initial_budget": faiss_ctx.initial_budget,
            "stress_lower_bytes": int(faiss_ctx.initial_budget * faiss_ctx.floor_factor)
                if faiss_ctx.initial_budget else faiss_ctx.min_guarantee,
            "stress_upper_bytes": int(faiss_ctx.initial_budget * faiss_ctx.headroom_factor)
                if faiss_ctx.initial_budget else faiss_ctx.max_limit,
        },
        "kvcached": {
            "name": kv_ctx.name,
            "ipc_name": kv_ctx.kv_ipc_name,
            "min_guarantee": kv_ctx.min_guarantee,
            "max_limit": kv_ctx.max_limit,
            "target_init_budget": kv_ctx.target_init_budget,
            "initial_budget": kv_ctx.initial_budget,
            "stress_lower_bytes": int(kv_ctx.initial_budget * kv_ctx.floor_factor)
                if kv_ctx.initial_budget else kv_ctx.min_guarantee,
            "stress_upper_bytes": int(kv_ctx.initial_budget * kv_ctx.headroom_factor)
                if kv_ctx.initial_budget else kv_ctx.max_limit,
        },
        "intervals_s": intervals,
        "duration_s": args.duration,
        "cooldown_s": args.cooldown,
        "seed": args.seed,
        "floor_factor": args.floor_factor,
        "headroom_factor": args.headroom_factor,
        "reset_timeout_s": args.reset_timeout_s,
    }, indent=2))

    # Signal: on SIGINT/SIGTERM, request orderly shutdown + restore.
    stop_flag = {"requested": False}

    def _signal_handler(signum, frame):
        logger.warning("signal %d received — finishing current interval then stopping", signum)
        stop_flag["requested"] = True

    signal.signal(signal.SIGINT, _signal_handler)
    signal.signal(signal.SIGTERM, _signal_handler)

    # Use a small thread pool for InfUMAClient (blocking Unix-socket calls).
    executor = concurrent.futures.ThreadPoolExecutor(max_workers=4)

    overall: List[Dict[str, Any]] = []
    try:
        for idx, interval_s in enumerate(intervals):
            if stop_flag["requested"]:
                logger.warning("Stop flag set; skipping remaining intervals.")
                break
            interval_dir = out_dir / f"interval_{int(interval_s)}s"

            # Always reset both components to target_init_budget at the
            # start of EVERY interval. target_init_budget defaults to the
            # launch-time SHM total, so this fires even when the user
            # didn't pass --faiss-init-budget / --kv-init-budget. Same
            # baseline → comparable cadence cohorts.
            reset_to_init_budget(client, faiss_ctx, f"pre-interval-{idx + 1}",
                                  timeout_s=args.reset_timeout_s)
            reset_to_init_budget(client, kv_ctx, f"pre-interval-{idx + 1}",
                                  timeout_s=args.reset_timeout_s)

            logger.info("=== Starting interval %s (%.1fs) → %s ===",
                        idx + 1, interval_s, interval_dir)
            summary = asyncio.run(run_interval(
                client=client,
                executor=executor,
                faiss_ctx=faiss_ctx,
                kv_ctx=kv_ctx,
                interval_s=interval_s,
                duration_s=float(args.duration),
                interval_dir=interval_dir,
                seed=args.seed + idx * 97,
            ))
            overall.append(summary)

            # Cooldown: just idle. The next iteration's pre-interval reset
            # will snap budgets back to target_init_budget; no need to do
            # it twice.
            if idx < len(intervals) - 1 and not stop_flag["requested"]:
                logger.info("Cooldown %.1fs", args.cooldown)
                time.sleep(args.cooldown)
    finally:
        # Always try to restore initial budgets to avoid stranding services.
        for ctx in (faiss_ctx, kv_ctx):
            if ctx.initial_budget and ctx.initial_budget > 0:
                try:
                    client.set_memory_budget(ctx.name, ctx.initial_budget)
                    logger.info("[final-restore %s] → %d bytes", ctx.name, ctx.initial_budget)
                except Exception as e:
                    logger.warning("[final-restore %s] failed: %s", ctx.name, e)
        executor.shutdown(wait=False)

    # Final rollup.
    (out_dir / "report.md").write_text(_rollup_report(overall))
    (out_dir / "report.json").write_text(json.dumps(overall, indent=2, default=str))
    logger.info("Done. Results in %s", out_dir)

    # Hard assertion: no REJECT_BUG.
    exit_code = 0
    for summ in overall:
        for label in ("faiss", "kvcached"):
            if summ[label].get("reject_bug", 0) > 0:
                logger.error(
                    "REJECT_BUG > 0 in interval %ss / %s: %d",
                    summ["interval_s"], label, summ[label]["reject_bug"],
                )
                exit_code = 1
    return exit_code


def _rollup_report(summaries: List[Dict[str, Any]]) -> str:
    lines: List[str] = ["# Stress scale summary (paired shrink-expand)\n"]
    lines.append(
        "Each pair moves `delta` bytes from one component to the other. "
        "Shrinker role alternates per pair. Shrink is issued BEFORE expand "
        "within each pair. `cadence` is the target time between two "
        "consecutive pair STARTS (= one full shrink+expand switch cycle); "
        "`overrun` is the count of pairs whose wall time exceeded that "
        "cadence (so the next pair started with zero sleep).\n"
    )
    lines.append("| Cadence | Target rate | Achieved rate | Pairs | Wall s | Overrun | Swap | Both OK | Shrink only | Expand only | Neither | Collapsed | Saturated |")
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for summ in summaries:
        iv = summ["interval_s"]
        wall = summ.get("wall_elapsed_s") or summ.get("duration_s", 1) or 1
        pairs = summ.get("pairs_total", 0)
        po = summ.get("pair_outcomes", {})
        lines.append(
            f"| {iv}s | {1.0/iv:.2f}/s | {pairs/wall:.3f}/s | {pairs} | "
            f"{wall:.1f} | "
            f"{po.get('overrun', 0)} | "
            f"{po.get('role_swapped', 0)} | "
            f"{po.get('paired_both_success', 0)} | "
            f"{po.get('paired_shrink_only', 0)} | "
            f"{po.get('paired_expand_only', 0)} | "
            f"{po.get('paired_neither', 0)} | "
            f"{po.get('bounds_collapsed', 0)} | "
            f"{po.get('bounds_saturated', 0)} |"
        )
    lines.append("")
    lines.append("| Cadence | Pair p50 ms | Pair p99 ms | Pair max ms |")
    lines.append("|---|---:|---:|---:|")
    for summ in summaries:
        iv = summ["interval_s"]
        pt = summ.get("pair_timing") or {}
        lines.append(
            f"| {iv}s | "
            f"{pt.get('pair_wall_ms_p50', 0):.1f} | "
            f"{pt.get('pair_wall_ms_p99', 0):.1f} | "
            f"{pt.get('pair_wall_ms_max', 0):.1f} |"
        )
    lines.append("")
    lines.append("| Cadence | Comp | attempted | hard | soft | reject_legal | reject_bug | p50 ms | p99 ms |")
    lines.append("|---|---|---:|---:|---:|---:|---:|---:|---:|")
    for summ in summaries:
        iv = summ["interval_s"]
        for label in ("faiss", "kvcached"):
            s = summ[label]
            lines.append(
                f"| {iv}s | {label} | {s.get('commands_attempted', 0)} | "
                f"{s.get('hard_success', 0)} | {s.get('soft_success', 0)} | "
                f"{s.get('reject_legal', 0)} | {s.get('reject_bug', 0)} | "
                f"{s.get('latency_ms_p50', 0):.1f} | {s.get('latency_ms_p99', 0):.1f} |"
            )
    lines.append("")
    return "\n".join(lines)


if __name__ == "__main__":
    sys.exit(main())
