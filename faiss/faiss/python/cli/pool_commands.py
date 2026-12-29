# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""
Pool management commands for faissctl.

Provides commands for managing GPU memory pools via IPC:
- pool list: List all GPU pools
- pool stats: Show pool statistics
- pool expand: Expand pool size
- pool shrink: Shrink pool size
"""

import glob
import sys
from typing import Any, Dict, List, Optional

from .meminfo_reader import MemInfoReader, MemInfoSnapshot
from .utils import (
    clr,
    format_percentage,
    format_size,
    parse_size,
    print_error,
    print_success,
    print_warning,
    PoolNotFoundError,
)


def get_pool_controller_safe(device_id: int):
    """
    Safely get pool controller for device.
    
    Args:
        device_id: GPU device ID
        
    Returns:
        GpuPoolController instance
        
    Raises:
        PoolNotFoundError: If pool doesn't exist or IPC not available
    """
    try:
        # Import here to avoid heavy import at module load time
        from faiss.gpu_pool_controller import get_pool_controller
        
        ctrl = get_pool_controller(device_id)
        if ctrl is None:
            raise PoolNotFoundError(
                f"GPU {device_id} pool not found. "
                f"Make sure the pool is initialized with IPC enabled."
            )
        return ctrl
    except ImportError as e:
        raise PoolNotFoundError(f"Failed to import GpuPoolController: {e}")
    except Exception as e:
        raise PoolNotFoundError(f"Failed to connect to GPU {device_id} pool: {e}")


def detect_gpu_pools() -> List[int]:
    """
    Detect all available GPU pools by scanning /dev/shm.

    Returns:
        List of device IDs with available pools
    """
    pools = []
    pool_paths = glob.glob("/dev/shm/faiss_gpu_pool_ctrl_*")

    for pool_path in sorted(pool_paths):
        try:
            # Extract device ID from path like /dev/shm/faiss_gpu_pool_ctrl_0
            dev_id_str = pool_path.split("_")[-1]
            dev_id = int(dev_id_str)
            pools.append(dev_id)
        except (ValueError, IndexError):
            continue
    # Numeric sort so device 10 comes after device 2.
    pools.sort()
    return pools


def _collect_stats(device_id: int) -> Dict[str, Any]:
    """Build the enriched stats dict for a device by merging Ctrl + MemInfo.

    Keys present in every return value (backward compatible with prior
    ``get_stats()`` shape — these values come from ShmControlBlock):
        - total_bytes          Pool total from Ctrl (elastic pool only)
        - used_bytes           = total - available
        - available_bytes      From Ctrl.availableBytes
        - utilization          used_bytes / total_bytes (may be 0.0)

    Additional keys (``None`` when MemInfo SHM is unavailable — typical for
    legacy deployments or CPU-only engines):
        - meminfo_total_bytes       Pool + pinned oversized (engine view)
        - meminfo_used_bytes        Engine's own used accounting
        - prealloc_bytes            Pool prealloc (not yet handed out)
        - upper_bound_bytes         MUB (expand ceiling)
        - pinned_oversized_bytes    meminfo_total − ctrl_total, clamped ≥ 0
        - meminfo_utilization       meminfo_used / meminfo_total
        - room_to_expand_bytes      max(0, MUB − meminfo_total)

    Raises ``PoolNotFoundError`` when the Ctrl block can't be reached; the
    enriched MemInfo keys merely fall back to None.
    """
    ctrl = get_pool_controller_safe(device_id)
    base = ctrl.get_stats()  # {total_bytes, used_bytes, available_bytes, utilization}

    stats: Dict[str, Any] = dict(base)
    stats["device_id"] = int(device_id)

    reader = MemInfoReader(device_id)
    try:
        snap: Optional[MemInfoSnapshot] = reader.read()
    finally:
        reader.close()

    if snap is None:
        stats.update({
            "meminfo_total_bytes": None,
            "meminfo_used_bytes": None,
            "prealloc_bytes": None,
            "upper_bound_bytes": None,
            "pinned_oversized_bytes": None,
            "meminfo_utilization": None,
            "room_to_expand_bytes": None,
        })
        return stats

    ctrl_total = int(base.get("total_bytes") or 0)
    pinned = max(0, int(snap.total_size) - ctrl_total) if ctrl_total > 0 else None
    mi_util = (
        (snap.used_size / snap.total_size) if snap.total_size > 0 else 0.0
    )
    stats.update({
        "meminfo_total_bytes": int(snap.total_size),
        "meminfo_used_bytes": int(snap.used_size),
        "prealloc_bytes": int(snap.prealloc_size),
        "upper_bound_bytes": (
            int(snap.upper_bound_size) if snap.upper_bound_size is not None else None
        ),
        "pinned_oversized_bytes": pinned,
        "meminfo_utilization": float(mi_util),
        "room_to_expand_bytes": snap.room_to_expand(),
    })
    return stats


def _fmt_or_na(value: Optional[int]) -> str:
    """Format bytes, or ``n/a`` when the upstream value is missing."""
    return "n/a" if value is None else format_size(int(value))


def _fmt_pct_or_na(used: Optional[int], total: Optional[int]) -> str:
    if used is None or total is None or total <= 0:
        return "n/a"
    return format_percentage(int(used), int(total))


def _aggregate_stats(pools: List[int]) -> Dict[str, Any]:
    """Collect per-device stats and roll up cluster-level totals.

    Returns a dict with:
        - ``devices``: list of per-device stats dicts (same shape as
          ``_collect_stats`` output, plus ``error`` on failure)
        - ``totals``: sums/mins where meaningful:
              pool_total_bytes         = Σ Ctrl total
              meminfo_total_bytes      = Σ MemInfo total  (None when any missing)
              used_bytes               = Σ Ctrl used
              available_bytes          = Σ Ctrl available
              pinned_oversized_bytes   = Σ pinned         (None when any missing)
              upper_bound_bytes        = Σ MUB            (None when any missing)
              pool_utilization         = used / pool_total
              meminfo_utilization      = Σ meminfo_used / meminfo_total (when all present)
              n_devices                = len(devices)
    """
    per_device: List[Dict[str, Any]] = []
    for dev in pools:
        try:
            per_device.append(_collect_stats(dev))
        except PoolNotFoundError as e:
            per_device.append({"device_id": dev, "error": str(e)})

    def _sum(key: str, require_all: bool = False) -> Optional[int]:
        acc = 0
        for d in per_device:
            if "error" in d:
                if require_all:
                    return None
                continue
            v = d.get(key)
            if v is None:
                if require_all:
                    return None
                continue
            acc += int(v)
        return acc

    pool_total = _sum("total_bytes") or 0
    used = _sum("used_bytes") or 0
    available = _sum("available_bytes") or 0
    meminfo_total = _sum("meminfo_total_bytes", require_all=True)
    meminfo_used = _sum("meminfo_used_bytes", require_all=True)
    pinned = _sum("pinned_oversized_bytes", require_all=True)
    mub = _sum("upper_bound_bytes", require_all=True)

    totals = {
        "n_devices": sum(1 for d in per_device if "error" not in d),
        "pool_total_bytes": pool_total,
        "used_bytes": used,
        "available_bytes": available,
        "pool_utilization": (used / pool_total) if pool_total > 0 else 0.0,
        "meminfo_total_bytes": meminfo_total,
        "meminfo_used_bytes": meminfo_used,
        "meminfo_utilization": (
            (meminfo_used / meminfo_total)
            if (meminfo_used is not None and meminfo_total and meminfo_total > 0)
            else None
        ),
        "pinned_oversized_bytes": pinned,
        "upper_bound_bytes": mub,
        "room_to_expand_bytes": (
            max(0, mub - meminfo_total)
            if (mub is not None and meminfo_total is not None)
            else None
        ),
    }
    return {"devices": per_device, "totals": totals}


def cmd_pool_summary(json_output: bool = False) -> int:
    """Cluster-wide aggregate of all GPU pools."""
    pools = detect_gpu_pools()
    if not pools:
        print_warning("No GPU memory pools found.")
        return 0

    agg = _aggregate_stats(pools)
    totals = agg["totals"]

    if json_output:
        import json
        print(json.dumps(agg, indent=2))
        return 0

    print(clr("Cluster Pool Summary", 'cyan', bold=True))
    print("=" * 50)
    print(f"  Devices:               {totals['n_devices']}")
    print(f"  Pool Total (Σ Ctrl):   {format_size(totals['pool_total_bytes'])}")
    print(f"  MemInfo Total:         {_fmt_or_na(totals['meminfo_total_bytes'])}")
    print(f"  Pinned Oversized:      {_fmt_or_na(totals['pinned_oversized_bytes'])}")
    print(f"  Used:                  {format_size(totals['used_bytes'])}")
    print(f"  Available:             {format_size(totals['available_bytes'])}")
    print(
        f"  Pool Utilization:      "
        f"{format_percentage(totals['used_bytes'], totals['pool_total_bytes'])}"
    )
    mi_util = totals.get("meminfo_utilization")
    if mi_util is None:
        print("  MemInfo Utilization:   n/a")
    else:
        print(f"  MemInfo Utilization:   {mi_util * 100:.1f}%")
    print(f"  Upper Bound (Σ MUB):   {_fmt_or_na(totals['upper_bound_bytes'])}")
    room = totals.get("room_to_expand_bytes")
    if room is not None:
        sign = "+" if room > 0 else ""
        print(f"  Room to Expand:        {sign}{format_size(room)}")
    print()
    return 0


def cmd_pool_list(json_output: bool = False) -> int:
    """
    List all GPU memory pools.

    Args:
        json_output: If True, output as JSON

    Returns:
        Exit code (0 for success, 1 for error)
    """
    pools = detect_gpu_pools()

    if not pools:
        print_warning("No GPU memory pools found.")
        print("Make sure Faiss GPU pools are initialized with IPC enabled.")
        return 0

    if json_output:
        import json
        pool_data = []
        for dev_id in pools:
            try:
                pool_data.append(_collect_stats(dev_id))
            except PoolNotFoundError as e:
                pool_data.append({
                    "device_id": dev_id,
                    "error": str(e),
                })
        print(json.dumps(pool_data, indent=2))
        return 0

    # Table header. Added two columns: MemInfo Tot and MUB (n/a when the
    # MemInfo SHM is absent, e.g. legacy deployments).
    header = (
        f"{'Device':<8} {'Pool Total':<12} {'MemInfo Tot':<12} "
        f"{'Used':<12} {'Available':<12} {'Util':<8} {'MUB':<10}"
    )
    print(clr(header, 'cyan', bold=True))
    print("-" * len(header))

    per_device_cached = []
    for dev_id in pools:
        try:
            stats = _collect_stats(dev_id)
            per_device_cached.append((dev_id, stats))

            pool_total = format_size(stats["total_bytes"])
            mi_total = _fmt_or_na(stats.get("meminfo_total_bytes"))
            used = format_size(stats["used_bytes"])
            available = format_size(stats["available_bytes"])
            # Plain-text percent so the column width calc isn't thrown off
            # by ANSI escape bytes from ``format_percentage``. Color is
            # sacrificed in the table cell for alignment.
            util_pct = stats["utilization"] * 100
            util = f"{util_pct:.1f}%"
            mub = _fmt_or_na(stats.get("upper_bound_bytes"))

            print(
                f"{dev_id:<8} {pool_total:<12} {mi_total:<12} "
                f"{used:<12} {available:<12} {util:<8} {mub:<10}"
            )
        except PoolNotFoundError as e:
            per_device_cached.append((dev_id, {"error": str(e)}))
            print(f"{dev_id:<8} {clr(str(e), 'red')}")

    # Totals row — only meaningful when we saw ≥2 devices.
    if len([d for _, d in per_device_cached if "error" not in d]) >= 2:
        agg = _aggregate_stats([d for d, _ in per_device_cached])["totals"]
        tot_pool = agg["pool_total_bytes"]
        tot_used = agg["used_bytes"]
        tot_util = f"{(tot_used / tot_pool * 100):.1f}%" if tot_pool > 0 else "0%"
        print("-" * len(header))
        print(
            f"{'TOTAL':<8} "
            f"{format_size(tot_pool):<12} "
            f"{_fmt_or_na(agg['meminfo_total_bytes']):<12} "
            f"{format_size(tot_used):<12} "
            f"{format_size(agg['available_bytes']):<12} "
            f"{tot_util:<8} "
            f"{_fmt_or_na(agg['upper_bound_bytes']):<10}"
        )

    return 0


def cmd_pool_stats(device_id: int, json_output: bool = False) -> int:
    """
    Show detailed statistics for a specific GPU pool.

    Args:
        device_id: GPU device ID
        json_output: If True, output as JSON

    Returns:
        Exit code (0 for success, 1 for error)
    """
    try:
        stats = _collect_stats(device_id)
    except PoolNotFoundError as e:
        print_error(str(e))
        return 1

    if json_output:
        import json
        print(json.dumps(stats, indent=2))
        return 0

    print(clr(f"GPU {device_id} Memory Pool Statistics", 'cyan', bold=True))
    print("=" * 50)
    # --- Ctrl view (original fields; kept verbatim for scripts) ---
    print(f"  Pool Total (Ctrl):     {format_size(stats['total_bytes'])}")
    print(f"  Used (Pool):           {format_size(stats['used_bytes'])}")
    print(f"  Available:             {format_size(stats['available_bytes'])}")
    print(
        f"  Pool Utilization:      "
        f"{format_percentage(stats['used_bytes'], stats['total_bytes'])}"
    )

    # --- MemInfo view (new; engine + pinned-aware) ---
    mi_total = stats.get("meminfo_total_bytes")
    if mi_total is None:
        print()
        print("  MemInfo: n/a (SHM segment not available)")
        return 0

    print()
    print(f"  MemInfo Total:         {_fmt_or_na(mi_total)}")
    print(f"  Used (MemInfo):        {_fmt_or_na(stats.get('meminfo_used_bytes'))}")
    print(f"  Prealloc:              {_fmt_or_na(stats.get('prealloc_bytes'))}")
    print(f"  Pinned Oversized:      {_fmt_or_na(stats.get('pinned_oversized_bytes'))}")
    print(
        f"  MemInfo Utilization:   "
        f"{_fmt_pct_or_na(stats.get('meminfo_used_bytes'), mi_total)}"
    )
    print(f"  Upper Bound (MUB):     {_fmt_or_na(stats.get('upper_bound_bytes'))}")

    room = stats.get("room_to_expand_bytes")
    if room is not None:
        sign = "+" if room > 0 else ""
        print(f"  Room to Expand:        {sign}{format_size(room)}")
    print()

    return 0


def _read_mub(device_id: int) -> Optional[int]:
    """Return MUB (upper_bound_size) bytes, or None when unavailable."""
    reader = MemInfoReader(device_id)
    try:
        snap = reader.read()
    finally:
        reader.close()
    if snap is None:
        return None
    return snap.upper_bound_size


def _cmd_pool_resize_all(
    action: str,           # "expand" or "shrink"
    target_size: str,
    timeout_ms: int,
    force: bool,
) -> int:
    """Broadcast expand/shrink to every detected device.

    Reports per-device outcomes, then returns 0 when every device succeeded
    (SUCCESS or PARTIAL), 1 if any FAILED or controller unreachable.
    """
    try:
        target_bytes = parse_size(target_size)
    except ValueError as e:
        print_error(f"Invalid size '{target_size}': {e}")
        return 1

    pools = detect_gpu_pools()
    if not pools:
        print_error("No GPU memory pools found.")
        return 1

    past_tense = "expanded" if action == "expand" else "shrunk"

    print(
        f"{action.capitalize()}ing {len(pools)} pool(s) to "
        f"{format_size(target_bytes)}..."
    )
    any_failed = False
    for dev_id in pools:
        # Pre-checks before issuing the RPC.
        if action == "expand":
            if not force:
                mub = _read_mub(dev_id)
                if mub is not None and target_bytes > mub:
                    print_warning(
                        f"GPU {dev_id}: target {format_size(target_bytes)} > "
                        f"MUB {format_size(mub)} — request will be clamped."
                    )

        # Fast-path: semantic no-op when target is in the wrong direction.
        try:
            cur_total = int(get_pool_controller_safe(dev_id).get_stats().get("total_bytes", 0))
        except PoolNotFoundError as e:
            print_error(f"GPU {dev_id}: {e}")
            any_failed = True
            continue
        if action == "shrink" and target_bytes >= cur_total:
            print_warning(
                f"GPU {dev_id}: target {format_size(target_bytes)} ≥ current "
                f"{format_size(cur_total)} — no shrink needed, skipped."
            )
            continue
        if action == "expand" and target_bytes <= cur_total:
            print_warning(
                f"GPU {dev_id}: target {format_size(target_bytes)} ≤ current "
                f"{format_size(cur_total)} — no expand needed, skipped."
            )
            continue

        try:
            ctrl = get_pool_controller_safe(dev_id)
        except PoolNotFoundError as e:
            print_error(f"GPU {dev_id}: {e}")
            any_failed = True
            continue
        try:
            if action == "expand":
                result = ctrl.expand(target_bytes, timeout_ms=timeout_ms)
            else:
                result = ctrl.shrink(target_bytes, timeout_ms=timeout_ms)
        except Exception as exc:
            print_error(f"GPU {dev_id}: {action} call failed: {exc}")
            any_failed = True
            continue

        status = result.get("status", -1)
        actual_size = result.get("actual_size", 0)
        error = result.get("error", "")
        delta = int(actual_size) - cur_total  # signed; >0 for expand, <0 for shrink
        if status == 1:                 # SUCCESS
            print_success(
                f"GPU {dev_id}: {past_tense} to {format_size(actual_size)}."
            )
        elif status == 3:               # PARTIAL
            print_warning(
                f"GPU {dev_id}: {past_tense} partially to "
                f"{format_size(actual_size)}."
            )
        elif status == 0:               # PENDING
            # C++ sometimes reports PENDING when an expand was clamped at
            # MUB or a shrink hit a chunk boundary — i.e., work WAS done
            # but the status field lags. Infer from ``actual_size`` vs
            # ``cur_total``: when the size actually changed, surface the
            # real delta instead of reporting "unchanged".
            if delta != 0 and (
                (action == "expand" and delta > 0) or
                (action == "shrink" and delta < 0)
            ):
                print_warning(
                    f"GPU {dev_id}: {past_tense} to {format_size(actual_size)} "
                    f"(engine reported PENDING; likely MUB-clamped "
                    f"expand or chunk-boundary shrink)."
                )
            else:
                print_warning(
                    f"GPU {dev_id}: unchanged at {format_size(actual_size)} "
                    f"(no-op: already at target or sub-chunk delta)."
                )
        elif status == 2:               # FAILED
            print_error(f"GPU {dev_id}: {action} failed: {error}")
            any_failed = True
        else:
            print_error(f"GPU {dev_id}: unexpected status {status}")
            any_failed = True
    return 1 if any_failed else 0


def cmd_pool_expand(
    device_id: Optional[int],
    target_size: str,
    timeout_ms: int = 5000,
    force: bool = False,
    all_devices: bool = False,
) -> int:
    """
    Expand GPU memory pool to at least the target size.

    Args:
        device_id: GPU device ID (ignored when ``all_devices=True``)
        target_size: Target size (e.g., "2G", "512M")
        timeout_ms: Timeout in milliseconds
        force: Skip the MUB pre-check and any interactive confirmation.
        all_devices: Apply the expand to every detected pool; aggregates
            per-device results and returns 0 if every device hit SUCCESS
            or PARTIAL (not a FAILED).

    Returns:
        Exit code (0 for success, 1 for error)
    """
    if all_devices:
        return _cmd_pool_resize_all("expand", target_size, timeout_ms, force)

    if device_id is None:
        print_error("device_id is required unless --all is used")
        return 1
    try:
        target_bytes = parse_size(target_size)
    except ValueError as e:
        print_error(f"Invalid size '{target_size}': {e}")
        return 1

    # MUB pre-check: if the target provably exceeds the engine's expand
    # ceiling, warn before issuing the RPC. On an interactive TTY we also
    # ask for confirmation so an accidental fat-fingered value doesn't
    # silently get clamped. --force bypasses both.
    if not force:
        mub = _read_mub(device_id)
        if mub is not None and target_bytes > mub:
            print_warning(
                f"Target {format_size(target_bytes)} exceeds upper bound "
                f"(MUB) {format_size(mub)}. "
                f"Request will be clamped by the engine."
            )
            if sys.stdin.isatty() and sys.stdout.isatty():
                try:
                    reply = input("Continue anyway? [y/N]: ").strip().lower()
                except EOFError:
                    reply = ""
                if reply not in ("y", "yes"):
                    print("Aborted.")
                    return 0

    try:
        ctrl = get_pool_controller_safe(device_id)
    except PoolNotFoundError as e:
        print_error(str(e))
        return 1

    # Direction sanity: ``expand`` shouldn't lower the pool size.
    try:
        cur_total = int(ctrl.get_stats().get("total_bytes", 0))
    except Exception:
        cur_total = 0
    if cur_total > 0 and target_bytes <= cur_total:
        print_warning(
            f"Target {format_size(target_bytes)} ≤ current "
            f"{format_size(cur_total)} — no expand needed, skipped."
        )
        return 0

    print(f"Expanding GPU {device_id} pool to {format_size(target_bytes)}...")
    
    try:
        result = ctrl.expand(target_bytes, timeout_ms=timeout_ms)
        
        status = result.get("status", -1)
        actual_size = result.get("actual_size", 0)
        error = result.get("error", "")
        
        if status == 1:  # SUCCESS
            print_success(
                f"Pool expanded successfully. "
                f"Current size: {format_size(actual_size)}"
            )
            return 0
        elif status == 3:  # PARTIAL — C++ clamped at MUB (upper_bound_size).
            # Not an error: the pool grew as much as the engine allows, just
            # not all the way to the requested target.
            print_warning(
                f"Pool partially expanded to {format_size(actual_size)} "
                f"(capped by upper-bound / MUB)."
            )
            return 0
        elif status == 0:  # PENDING — infer real outcome from size delta.
            if cur_total > 0 and int(actual_size) > cur_total:
                print_warning(
                    f"Pool expanded to {format_size(actual_size)} "
                    f"(engine reported PENDING; likely MUB-clamped)."
                )
            else:
                print_warning(
                    f"Pool unchanged at {format_size(actual_size)} "
                    f"(no-op: request below one-chunk granularity or target already satisfied)."
                )
            return 0
        elif status == 2:  # FAILED
            print_error(f"Expansion failed: {error}")
            return 1
        else:
            print_error(f"Unexpected status: {status}")
            return 1
    except Exception as e:
        print_error(f"Expansion failed: {e}")
        return 1


def cmd_pool_shrink(
    device_id: Optional[int],
    target_size: str,
    timeout_ms: int = 5000,
    all_devices: bool = False,
) -> int:
    """
    Shrink GPU memory pool to at most the target size.

    Args:
        device_id: GPU device ID (ignored when ``all_devices=True``)
        target_size: Target size (e.g., "1G", "256M")
        timeout_ms: Timeout in milliseconds
        all_devices: Apply to every detected pool.

    Returns:
        Exit code (0 for success, 1 for error)
    """
    if all_devices:
        return _cmd_pool_resize_all("shrink", target_size, timeout_ms, force=False)

    if device_id is None:
        print_error("device_id is required unless --all is used")
        return 1
    try:
        target_bytes = parse_size(target_size)
    except ValueError as e:
        print_error(f"Invalid size '{target_size}': {e}")
        return 1
    
    try:
        ctrl = get_pool_controller_safe(device_id)
    except PoolNotFoundError as e:
        print_error(str(e))
        return 1
    
    # Get current stats to warn if target is below used
    stats = ctrl.get_stats()
    cur_total = int(stats.get("total_bytes", 0))

    # Direction sanity: ``shrink`` shouldn't grow the pool size.
    if cur_total > 0 and target_bytes >= cur_total:
        print_warning(
            f"Target {format_size(target_bytes)} ≥ current "
            f"{format_size(cur_total)} — no shrink needed, skipped."
        )
        return 0

    if target_bytes < stats["used_bytes"]:
        print_warning(
            f"Target size {format_size(target_bytes)} is less than "
            f"used memory {format_size(stats['used_bytes'])}. "
            f"Pool can only shrink to fit actual usage."
        )

    print(f"Shrinking GPU {device_id} pool to {format_size(target_bytes)}...")
    
    try:
        result = ctrl.shrink(target_bytes, timeout_ms=timeout_ms)
        
        status = result.get("status", -1)
        actual_size = result.get("actual_size", 0)
        error = result.get("error", "")
        
        if status == 1:  # SUCCESS
            print_success(
                f"Pool shrunk successfully. "
                f"Current size: {format_size(actual_size)}"
            )
            return 0
        elif status == 3:  # PARTIAL
            print_warning(
                f"Pool partially shrunk to {format_size(actual_size)}. "
                f"Some chunks could not be released (may be in use)."
            )
            return 0
        elif status == 0:  # PENDING — infer real outcome from size delta.
            if cur_total > 0 and int(actual_size) < cur_total:
                print_warning(
                    f"Pool shrunk to {format_size(actual_size)} "
                    f"(engine reported PENDING; likely chunk-boundary partial)."
                )
            else:
                print_warning(
                    f"Pool unchanged at {format_size(actual_size)} "
                    f"(no-op: request below one-chunk granularity or target already satisfied)."
                )
            return 0
        elif status == 2:  # FAILED
            print_error(f"Shrink failed: {error}")
            return 1
        else:
            print_error(f"Unexpected status: {status}")
            return 1
    except Exception as e:
        print_error(f"Shrink failed: {e}")
        return 1
