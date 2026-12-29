# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""IVF list management commands for faissctl.

These commands talk to the **running** Faiss engine over its Unix socket
(``FaissSocketServer``). The previous implementation loaded a CPU-only
``faiss.read_index`` in the CLI process and tried to call GPU methods on
it — that never worked because the CLI and server are separate processes.

Commands:
  - ``ivf status``          list evicted IDs per shard
  - ``ivf evict LID``       spill list LID to CPU (auto-locates the owning shard)
  - ``ivf load LID``        restore list LID to GPU (auto-locates the owning shard)

Shared ``--socket PATH`` argument allows pointing at a non-default
``FaissSocketServer``; otherwise the default
``/tmp/infuma/faiss-engine-<hash>/w0.sock`` is used.
"""

from __future__ import annotations

from typing import Dict, Optional

from .socket_client import FaissSocketClient, FaissSocketError
from .utils import clr, format_size, print_error, print_success, print_warning


def _connect(socket_path: Optional[str]) -> Optional[FaissSocketClient]:
    """Build a ``FaissSocketClient`` or print a helpful error and return None."""
    try:
        return FaissSocketClient(socket_path=socket_path)
    except FaissSocketError as exc:
        print_error(str(exc))
        return None


def _find_owning_shard(
    client: FaissSocketClient, list_id: int,
) -> Optional[int]:
    """Return the shard id (gpu_id) that owns ``list_id``, else ``None``.

    Uses ``get_pool_layout`` which enumerates resident + evicted lists per
    shard. For multi-GPU IndexShardsIVF each list belongs to exactly one
    shard. Single-GPU: always returns 0 if the list id is in range.
    """
    try:
        resp = client.get_pool_layout()
    except FaissSocketError as exc:
        print_error(f"Failed to query pool layout: {exc}")
        return None

    if resp.get("status") == "error":
        print_error(f"Server error: {resp.get('message', 'unknown')}")
        return None

    # Pool layout response is a dict of gpu_index -> {..., chunks: [{list_ids: [...]}], evicted_list_ids: [...]}
    # Also cross-check the explicit evicted_lists response so a list that's
    # currently CPU-resident still resolves to its owning shard.
    layout = resp.get("layout") or resp
    candidates: Dict[int, int] = {}

    # First pass: resident lists from chunks
    for sid_key, shard_info in layout.items():
        try:
            sid = int(sid_key)
        except (TypeError, ValueError):
            continue
        if not isinstance(shard_info, dict):
            continue
        for c in shard_info.get("chunks", []) or []:
            for lid in c.get("list_ids", []) or []:
                candidates[int(lid)] = sid
        for lid in shard_info.get("evicted_list_ids", []) or []:
            candidates.setdefault(int(lid), sid)

    # Second pass: evicted-list RPC, which reliably reports per-shard
    # evicted IDs even when the layout response didn't include them.
    try:
        ev_resp = client.get_evicted_lists()
        if ev_resp.get("status") == "success":
            for sid_key, lids in (ev_resp.get("shards") or {}).items():
                try:
                    sid = int(sid_key)
                except (TypeError, ValueError):
                    continue
                for lid in lids or []:
                    candidates.setdefault(int(lid), sid)
    except FaissSocketError:
        pass

    return candidates.get(int(list_id))


# ---------------------------------------------------------------------------
# ivf status
# ---------------------------------------------------------------------------


def cmd_ivf_status(
    json_output: bool = False, socket_path: Optional[str] = None,
) -> int:
    """Show per-shard evicted-list status for the running engine."""
    client = _connect(socket_path)
    if client is None:
        return 1

    try:
        resp = client.get_evicted_lists()
    except FaissSocketError as exc:
        print_error(str(exc))
        return 1

    if resp.get("status") != "success":
        print_error(f"Server error: {resp.get('message', 'unknown')}")
        return 1

    shards = resp.get("shards") or {}
    nlist = int(resp.get("nlist", 0))

    if json_output:
        import json
        payload = {
            "socket_path": client.socket_path,
            "nlist": nlist,
            "shards": {int(k): list(v) for k, v in shards.items()},
        }
        print(json.dumps(payload, indent=2))
        return 0

    print(clr("IVF List Status (live engine)", 'cyan', bold=True))
    print(f"Socket:  {client.socket_path}")
    print(f"Nlist:   {nlist}")
    print()

    # Per-shard table
    if not shards:
        print_warning("No shards reported by the engine.")
        return 0

    print(f"{'Shard':<8} {'On GPU':<10} {'On CPU':<10} {'Evicted %':<12}")
    print("-" * 44)
    total_evicted = 0
    for sid_key, ev in sorted(shards.items(), key=lambda kv: int(kv[0])):
        sid = int(sid_key)
        n_ev = len(ev or [])
        # We don't have per-shard owned count from this RPC; approximate by
        # evenly dividing nlist across shards when the engine didn't tell us.
        # Best-effort only; a dedicated per-shard `owned` count is a future
        # RPC addition.
        owned_approx = nlist // max(1, len(shards)) if nlist > 0 else 0
        on_gpu = max(0, owned_approx - n_ev) if owned_approx > 0 else "?"
        pct = f"{100.0 * n_ev / owned_approx:.1f}%" if owned_approx > 0 else "?"
        print(f"{sid:<8} {str(on_gpu):<10} {n_ev:<10} {pct:<12}")
        total_evicted += n_ev

    print()
    print(f"Total evicted: {total_evicted}")

    # If the user wants the raw list IDs, show them after the table (hidden
    # behind a size gate so a cluster with thousands of evicted lists
    # doesn't scroll off-screen).
    MAX_SHOW = 40
    for sid_key, ev in sorted(shards.items(), key=lambda kv: int(kv[0])):
        if not ev:
            continue
        sid = int(sid_key)
        ev_sorted = sorted(int(x) for x in ev)
        print()
        head = ev_sorted[:MAX_SHOW]
        tail = len(ev_sorted) - len(head)
        print(f"Shard {sid} evicted IDs ({len(ev_sorted)} total):")
        print("  " + ", ".join(str(x) for x in head)
              + (f" ... (+{tail} more)" if tail > 0 else ""))

    return 0


# ---------------------------------------------------------------------------
# ivf evict
# ---------------------------------------------------------------------------


def cmd_ivf_evict(
    list_id: int, socket_path: Optional[str] = None,
) -> int:
    """Evict ``list_id`` on whichever shard owns it."""
    client = _connect(socket_path)
    if client is None:
        return 1

    sid = _find_owning_shard(client, list_id)
    if sid is None:
        print_error(
            f"List {list_id} not found in any shard. Is the list_id valid "
            f"and within [0, nlist)?"
        )
        return 1

    print(f"Evicting list {list_id} on shard {sid}...")
    try:
        resp = client.evict_lists(sid, [list_id])
    except FaissSocketError as exc:
        print_error(str(exc))
        return 1

    status = resp.get("status")
    if status == "success":
        n = int(resp.get("bytes_evicted", 0))
        print_success(f"List {list_id} evicted ({format_size(n)})")
        return 0
    if status == "partial":
        failures = resp.get("failed") or []
        print_warning(
            f"Evict returned partial status. "
            f"Failures: {failures}"
        )
        return 0
    print_error(f"Server error: {resp.get('message', 'unknown')}")
    return 1


# ---------------------------------------------------------------------------
# ivf load
# ---------------------------------------------------------------------------


def cmd_ivf_load(
    list_id: int, socket_path: Optional[str] = None,
) -> int:
    """Unconditionally load ``list_id`` onto its owning shard."""
    client = _connect(socket_path)
    if client is None:
        return 1

    sid = _find_owning_shard(client, list_id)
    if sid is None:
        print_error(f"List {list_id} not found in any shard.")
        return 1

    print(f"Loading list {list_id} on shard {sid}...")
    try:
        resp = client.load_lists(sid, [list_id])
    except FaissSocketError as exc:
        print_error(str(exc))
        return 1

    status = resp.get("status")
    if status == "success":
        n = int(resp.get("bytes_loaded", 0))
        print_success(f"List {list_id} loaded ({format_size(n)})")
        return 0
    if status == "partial":
        failures = resp.get("failed") or []
        print_warning(f"Load returned partial status. Failures: {failures}")
        return 0
    print_error(f"Server error: {resp.get('message', 'unknown')}")
    return 1
