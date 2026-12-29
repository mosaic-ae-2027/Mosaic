"""
Faiss Engine Unix Socket Server for InfUMA management.

Accepts length-prefixed pickle messages (compatible with InfUMA's
UnixSocketBackend) and dispatches to the engine's GPU index operations.

Protocol: 4-byte big-endian length + pickle-serialized dict.

Commands:
  ping                -> {"status": "success"}
  get_global_stats    -> per-GPU pool + activation stats
  get_activation_stats {gpu_id} -> activation vector for one GPU
  rebalance {strategy, target_fill_fraction} -> trigger rebalance
  get_pool_layout     -> per-GPU chunk layout + resident lists + peer-access
                         matrix (T-F; coordinated-shrink planner input)
"""

import asyncio
import copy
import json
import logging
import os
import pickle
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

_scale_profile_lock = threading.Lock()


def _scale_profile_event(source: str, event: str, **fields: Any) -> None:
    path = os.environ.get("FAISS_SCALE_PROFILE_LOG")
    if not path:
        return
    try:
        rec = {
            "ts_ns": time.time_ns(),
            "steady_ns": time.monotonic_ns(),
            "source": source,
            "event": event,
        }
        rec.update(fields)
        out_path = Path(path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        line = json.dumps(rec, ensure_ascii=True, separators=(",", ":"))
        with _scale_profile_lock:
            with out_path.open("a", encoding="utf-8") as f:
                f.write(line + "\n")
    except Exception:
        logger.debug("[scale-profile] failed to write event", exc_info=True)


class _NullCM:
    """No-op context manager used when ``engine._search_lock`` is missing
    (single-thread test harnesses). Keeps the call sites tidy."""

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class _MaintenanceCM:
    """Wrap an engine maintenance lock and expose a visible maintenance flag."""

    def __init__(self, engine, inner):
        self._engine = engine
        self._inner = inner
        self._acquired = False

    def __enter__(self):
        try:
            setattr(self._engine, "_infuma_budget_maintenance_active", True)
        except Exception:
            pass
        acquired = self._inner.__enter__()
        self._acquired = acquired is not False
        if not self._acquired:
            try:
                setattr(self._engine, "_infuma_budget_maintenance_active", False)
            except Exception:
                pass
        return acquired

    def __exit__(self, *exc):
        try:
            return self._inner.__exit__(*exc)
        finally:
            try:
                setattr(self._engine, "_infuma_budget_maintenance_active", False)
            except Exception:
                pass


class FaissSocketServer:
    """Asyncio Unix domain socket server for Faiss engine management.

    Runs in a background thread and dispatches commands to the engine.
    """

    def __init__(
        self,
        engine,
        component_name: str = "faiss-engine",
        socket_dir: str = "/tmp/infuma",
    ):
        """
        Args:
            engine: FaissEngine instance with GPU index access
            component_name: Used for socket path generation
            socket_dir: Base directory for Unix sockets
        """
        self._engine = engine
        self._component_name = component_name
        self._socket_dir = socket_dir
        self._server: Optional[asyncio.AbstractServer] = None
        self._loop: Optional[asyncio.AbstractEventLoop] = None
        self._thread: Optional[Any] = None
        self._socket_path = self._make_socket_path()
        self._budget_effect_generation = 0
        self._budget_effect_generation_lock = threading.Lock()
        self._budget_operations = {}
        self._budget_operations_lock = threading.Lock()

    def _make_socket_path(self) -> str:
        suffix = uuid.uuid5(uuid.NAMESPACE_DNS, self._component_name).hex[:8]
        dirpath = os.path.join(self._socket_dir, f"{self._component_name}-{suffix}")
        return os.path.join(dirpath, "w0.sock")

    @property
    def socket_path(self) -> str:
        return self._socket_path

    def _maintenance_lock(self, timeout_s: Optional[float] = None):
        """Return a writer-side drain lock for admin mutations.

        ``_search_lock`` is an RWLock in production. Its writer lock blocks
        new search readers from entering, waits for already-entered searches
        to complete, then runs maintenance exclusively. Some tests use plain
        lock-like objects or no lock, so keep a conservative fallback.
        """
        lock = getattr(self._engine, "_search_lock", None)
        if lock is None:
            return _MaintenanceCM(self._engine, _NullCM())
        writer = getattr(lock, "writer", None)
        if callable(writer):
            return _MaintenanceCM(self._engine, writer(timeout_s=timeout_s))
        if hasattr(lock, "__enter__"):
            return _MaintenanceCM(self._engine, lock)
        return _MaintenanceCM(self._engine, _NullCM())

    @staticmethod
    def _maintenance_lock_acquired(token: Any) -> bool:
        """RWLock.writer yields False on timeout; other CMs yield truthy/self."""
        return token is not False

    @staticmethod
    def _u64_vector_to_list(raw: Any) -> list:
        """Convert SWIG UInt64Vector-like objects to a Python int list."""
        if raw is None:
            return []
        if isinstance(raw, (list, tuple)):
            return [int(x) for x in raw]

        size_fn = getattr(raw, "size", None)
        if callable(size_fn):
            try:
                n = int(size_fn())
                return [int(raw[i]) for i in range(n)]
            except Exception:
                pass

        try:
            return [int(x) for x in raw]
        except Exception:
            pass

        try:
            import faiss as _faiss  # type: ignore
            arr = _faiss.vector_to_array(raw)
            return [int(x) for x in arr.tolist()]
        except Exception:
            pass

        try:
            from ..gpu_wrappers import _uint64_vector_to_numpy
            arr = _uint64_vector_to_numpy(raw)
            return [int(x) for x in arr.tolist()]
        except Exception as exc:
            logger.debug("UInt64Vector conversion failed: %s", exc)
            return []

    async def _handle_client(
        self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter
    ):
        """Handle a single client connection.

        Splits exceptions into three buckets so log levels reflect cause:
          * asyncio.TimeoutError on the read path  -> WARNING (client slow)
          * Post-dispatch transport errors         -> WARNING (client gone,
            but the requested operation already ran to completion server-side;
            this is NOT a server bug and must not page operators)
          * Anything else                          -> ERROR (real server bug;
            still attempt the best-effort error reply)
        """
        # Three-state outcome tracking so the except arms can attribute cause.
        dispatch_started = False    # True after we successfully parsed a command.
        dispatch_succeeded = False  # True after _dispatch returned normally.
        cmd_name = "<unknown>"
        t0_ns = time.monotonic_ns()
        try:
            # Read length-prefixed message
            length_bytes = await asyncio.wait_for(reader.readexactly(4), timeout=10.0)
            length = int.from_bytes(length_bytes, "big")
            if length <= 0 or length > 100 * 1024 * 1024:
                writer.close()
                return

            data = await asyncio.wait_for(reader.readexactly(length), timeout=10.0)
            message = pickle.loads(data)
            cmd_name = str(message.get("cmd", "<unknown>"))
            dispatch_started = True

            # Dispatch command
            response = self._dispatch(message)
            dispatch_succeeded = True
            if cmd_name == "set_budget":
                logger.debug(
                    "FaissSocketServer: set_budget dispatch ok elapsed_ms=%d",
                    (time.monotonic_ns() - t0_ns) // 1_000_000,
                )

            # Send response
            resp_data = pickle.dumps(response)
            writer.write(len(resp_data).to_bytes(4, "big") + resp_data)
            await writer.drain()
        except asyncio.TimeoutError:
            logger.warning(
                "FaissSocketServer: client read timeout cmd=%s", cmd_name
            )
        except (
            BrokenPipeError,
            ConnectionResetError,
            ConnectionAbortedError,
            asyncio.IncompleteReadError,
        ) as exc:
            elapsed_ms = (time.monotonic_ns() - t0_ns) // 1_000_000
            if dispatch_succeeded:
                # Post-dispatch transport failure: the server-side operation
                # ran to completion (e.g. set_budget already applied SHM,
                # released the writer lock, polled convergence). The client
                # just gave up before we could deliver the response. Do NOT
                # try to send an error reply -- the socket is already broken.
                logger.warning(
                    "FaissSocketServer: client disconnected before response "
                    "delivered (operation completed); cmd=%s elapsed_ms=%d "
                    "cause=%s",
                    cmd_name, elapsed_ms, type(exc).__name__,
                )
            else:
                # Client disconnected mid-read (or mid-dispatch). Nothing we
                # can send back; not a server bug.
                logger.warning(
                    "FaissSocketServer: client disconnected before request "
                    "completed; cmd=%s elapsed_ms=%d phase=%s cause=%s",
                    cmd_name, elapsed_ms,
                    "dispatch" if dispatch_started else "read",
                    type(exc).__name__,
                )
        except Exception as e:
            # Genuine server-side failure path (pickle.PicklingError on
            # response serialization, _dispatch raising despite per-cmd
            # try/excepts, etc.). Keep the existing best-effort error reply.
            logger.error(
                "FaissSocketServer: error handling client cmd=%s: %s",
                cmd_name, e, exc_info=True,
            )
            try:
                error_resp = pickle.dumps({"status": "error", "message": str(e)})
                writer.write(len(error_resp).to_bytes(4, "big") + error_resp)
                await writer.drain()
            except Exception:
                pass
        finally:
            try:
                writer.close()
                await writer.wait_closed()
            except Exception:
                pass

    def _dispatch(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Dispatch a command message to the appropriate engine method."""
        cmd = message.get("cmd", "")

        if cmd == "ping":
            return {"status": "success"}

        if cmd == "get_global_stats":
            return self._cmd_get_global_stats()

        if cmd == "get_activation_stats":
            gpu_id = message.get("gpu_id", 0)
            return self._cmd_get_activation_stats(gpu_id)

        if cmd == "rebalance":
            strategy = message.get("strategy", "lru")
            fill_fraction = message.get("target_fill_fraction", 0.8)
            target_pool_bytes = message.get("target_pool_bytes", 0)
            gpu_id = message.get("gpu_id", None)
            reserve_bytes = message.get("reserve_bytes", 0)
            return self._cmd_rebalance(
                strategy, fill_fraction, target_pool_bytes,
                gpu_id=gpu_id, reserve_bytes=reserve_bytes,
            )

        if cmd == "evict_lists":
            # Simple evict: caller-supplied (gpu_id, list_ids) → goes through
            # gpu_wrappers.evict_ivf_lists so observability hook fires.
            gpu_id = message.get("gpu_id")
            list_ids = message.get("list_ids", [])
            return self._cmd_evict_lists(gpu_id, list_ids)

        if cmd == "load_lists":
            gpu_id = message.get("gpu_id")
            list_ids = message.get("list_ids", [])
            return self._cmd_load_lists(gpu_id, list_ids)

        if cmd == "get_evicted_lists":
            # Per-shard evicted list IDs, mirrors the /admin/evicted_lists REST.
            return self._cmd_get_evicted_lists()

        if cmd == "get_pool_layout":
            return self._cmd_get_pool_layout()

        if cmd == "coordinated_shrink_evict_lists":
            evictions = message.get("evictions", {})
            return self._cmd_coordinated_shrink_evict_lists(evictions)

        if cmd == "coordinated_shrink_migrate":
            migrations = message.get("migrations", [])
            return self._cmd_coordinated_shrink_migrate(migrations)

        if cmd == "compact":
            return self._cmd_compact(message)

        if cmd == "get_budget_operation":
            return self._cmd_get_budget_operation(str(message.get("command_id", "")))

        if cmd == "set_budget":
            return self._cmd_set_budget(message)

        return {"status": "error", "message": f"Unknown command: {cmd}"}

    def _cmd_get_global_stats(self) -> Dict[str, Any]:
        """Return per-GPU pool stats and activation summary."""
        try:
            engine = self._engine
            if not hasattr(engine, "index") or engine.index is None:
                return {"status": "error", "message": "No index loaded"}

            # Collect per-shard stats
            gpu_stats = []
            shards = self._get_shards()
            for i, shard in enumerate(shards):
                stats = {}
                if hasattr(shard, "getActivationStatsFlatVector"):
                    raw = self._u64_vector_to_list(
                        shard.getActivationStatsFlatVector()
                    )
                    stats["activation_stats_length"] = len(raw)
                if hasattr(shard, "isAutoFetchEnabled"):
                    stats["auto_fetch_enabled"] = shard.isAutoFetchEnabled()
                if hasattr(shard, "getAutoFetchStats"):
                    fs = shard.getAutoFetchStats()
                    stats["auto_fetch_total"] = fs.totalFetches
                gpu_stats.append({"gpu_index": i, **stats})

            response: Dict[str, Any] = {
                "status": "success",
                "gpu_stats": gpu_stats,
            }
            # NOTE: Phase 2: expose session-aware eviction signal
            # so InfUMA can correlate shrink decisions with active-session
            # protection size. Field is omitted when no footprint is wired.
            footprint = getattr(engine, "_session_footprint", None)
            if footprint is not None:
                try:
                    protect_set = footprint.get_protect_set()
                    response["session_eviction"] = {
                        "active_sessions": footprint.session_count(),
                        "protect_set_size": len(protect_set),
                    }
                except Exception:
                    pass
            return response
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _cmd_get_activation_stats(self, gpu_id: int) -> Dict[str, Any]:
        """Return activation stats for a specific GPU shard."""
        try:
            shards = self._get_shards()
            if gpu_id < 0 or gpu_id >= len(shards):
                return {"status": "error", "message": f"Invalid gpu_id: {gpu_id}"}

            shard = shards[gpu_id]
            if hasattr(shard, "getActivationStatsFlatVector"):
                raw = self._u64_vector_to_list(
                    shard.getActivationStatsFlatVector()
                )
                # raw is [list_id0, probe_count0, load_count0, last_probe_ts0, ...]
                stats = []
                for i in range(0, len(raw), 4):
                    if i + 3 < len(raw):
                        stats.append({
                            "list_id": int(raw[i]),
                            "probe_count": int(raw[i + 1]),
                            "load_count": int(raw[i + 2]),
                            "last_probe_ts": int(raw[i + 3]),
                        })
                return {"status": "success", "stats": stats}

            return {"status": "error", "message": "Activation stats not available"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _cmd_rebalance(
        self,
        strategy: str,
        fill_fraction: float,
        target_pool_bytes: int = 0,
        gpu_id=None,
        reserve_bytes: int = 0,
    ) -> Dict[str, Any]:
        """Trigger single-GPU IVF data rebalance (compact chunk + CPU/GPU heat balance).

        T-P: ``gpu_id`` (Optional[int]) selects a single shard; ``None``
        runs on every shard. ``strategy`` chooses the C++ sort criterion
        ("lfu" → frequency-based, anything else → recency).
        """
        try:
            engine = self._engine
            if hasattr(engine, "rebalance"):
                results = engine.rebalance(
                    target_fraction=fill_fraction,
                    reserve_bytes=int(reserve_bytes),
                    sort_by_frequency=(str(strategy).lower() in ("lfu", "frequency")),
                    override_pool_total_bytes=int(target_pool_bytes),
                    gpu_id=gpu_id,
                )
                return {"status": "success", "results": results}
            return {"status": "error", "message": "Engine does not support rebalance"}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _cmd_evict_lists(self, gpu_id, list_ids) -> Dict[str, Any]:
        """Evict (spill to CPU) a set of IVF lists on a specific shard.

        Returns ``{status, gpu_id, bytes_evicted, n_evicted, failed}``. The
        hook in ``gpu_wrappers.evict_ivf_lists`` fires once per list, so the
        observability swap log records each operation.
        """
        try:
            if gpu_id is None:
                return {"status": "error", "message": "gpu_id required"}
            shards = self._get_shards()
            gpu_id = int(gpu_id)
            if gpu_id < 0 or gpu_id >= len(shards):
                return {"status": "error", "message": f"Invalid gpu_id: {gpu_id}"}
            shard = shards[gpu_id]
            if not hasattr(shard, "evictCentroidToCpu"):
                return {"status": "error", "message": "Shard lacks evictCentroidToCpu"}

            from ..gpu_wrappers import evict_ivf_lists

            bytes_evicted = 0
            n_ok = 0
            failed = []
            with self._maintenance_lock() as acquired:
                if not self._maintenance_lock_acquired(acquired):
                    return {
                        "status": "error",
                        "message": "maintenance writer lock timeout",
                    }
                for raw in (list_ids or []):
                    try:
                        lid = int(raw)
                        freed = int(evict_ivf_lists(shard, lid))
                    except Exception as exc:
                        failed.append({"list_id": raw, "reason": str(exc)})
                        continue
                    bytes_evicted += freed
                    n_ok += 1

            return {
                "status": "success" if not failed else "partial",
                "gpu_id": gpu_id,
                "bytes_evicted": int(bytes_evicted),
                "n_evicted": int(n_ok),
                "failed": failed,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _cmd_load_lists(self, gpu_id, list_ids) -> Dict[str, Any]:
        """Unconditionally load a set of IVF lists onto a specific shard.

        Returns ``{status, gpu_id, bytes_loaded, n_loaded, failed}``.
        """
        try:
            if gpu_id is None:
                return {"status": "error", "message": "gpu_id required"}
            shards = self._get_shards()
            gpu_id = int(gpu_id)
            if gpu_id < 0 or gpu_id >= len(shards):
                return {"status": "error", "message": f"Invalid gpu_id: {gpu_id}"}
            shard = shards[gpu_id]
            if not hasattr(shard, "loadCentroidToGpu"):
                return {"status": "error", "message": "Shard lacks loadCentroidToGpu"}

            from ..gpu_wrappers import load_ivf_lists

            bytes_loaded = 0
            n_ok = 0
            failed = []
            with self._maintenance_lock() as acquired:
                if not self._maintenance_lock_acquired(acquired):
                    return {
                        "status": "error",
                        "message": "maintenance writer lock timeout",
                    }
                for raw in (list_ids or []):
                    try:
                        lid = int(raw)
                        got = int(load_ivf_lists(shard, lid))
                    except Exception as exc:
                        failed.append({"list_id": raw, "reason": str(exc)})
                        continue
                    bytes_loaded += got
                    n_ok += 1

            return {
                "status": "success" if not failed else "partial",
                "gpu_id": gpu_id,
                "bytes_loaded": int(bytes_loaded),
                "n_loaded": int(n_ok),
                "failed": failed,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _cmd_get_evicted_lists(self) -> Dict[str, Any]:
        """Per-shard snapshot of IVF list IDs that are currently on CPU.

        Returns ``{status, shards: {gpu_id: [list_ids]}, nlist}``. Single-GPU
        collapses to one entry with ``gpu_id=0``. Matches the shape used by
        ``/api/v1/admin/snapshot``'s ``evicted_lists`` section.
        """
        try:
            import faiss as _faiss

            shards = self._get_shards()
            out_shards: Dict[int, list] = {}
            for sid, shard in enumerate(shards):
                try:
                    ev = [int(x) for x in _faiss.get_evicted_lists(shard)]
                except Exception:
                    ev = []
                out_shards[sid] = ev

            nlist = 0
            idx = getattr(self._engine, "index", None)
            if idx is not None and hasattr(idx, "nlist"):
                try:
                    nlist = int(idx.nlist)
                except Exception:
                    nlist = 0

            return {
                "status": "success",
                "shards": out_shards,
                "nlist": nlist,
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # NOTE: T-F: atomic per-device layout snapshot for the
    # coordinated-shrink planner (INV-3/4/6/7).
    #
    # Response shape (per managed device):
    #   {
    #     gpu_index: {
    #       "device_id":          int,   # CUDA device ordinal
    #       "pool_total_bytes":   int,
    #       "pool_free_bytes":    int,
    #       "fixed_bytes":       int,   # non-elastic device overhead
    #       "chunks": [
    #         {
    #           "chunk_id":                 int,
    #           "base":                     int,   # uintptr_t
    #           "total_bytes":              int,
    #           "free_bytes":               int,
    #           "max_contiguous_free_bytes": int,
    #           "list_ids":                 [int, ...],  # lists resident on chunk
    #           "list_bytes":               [int, ...],  # parallel to list_ids
    #           "activation_score":         float,
    #         },
    #         ...
    #       ],
    #     },
    #     ...,
    #     "__meta__": {
    #       "peer_access_matrix": [[bool, ...], ...],  # indexed by gpu_index
    #       "device_ids":          [int, ...],          # CUDA ordinal per gpu_index
    #     },
    #   }
    #
    # Locking: the snapshot is taken under engine._search_lock so that shard
    # enumeration + per-shard getResidentListPtrs() (which grabs its own
    # evictionMutex_) observe a consistent view. The chunks themselves are
    # snapshotted by PreallocMemoryPool::getChunkInfo() under the pool's own
    # mutex. Per-shard enumeration is strictly sequential to avoid doubling
    # up locks across devices.
    def _cmd_get_pool_layout(self) -> Dict[str, Any]:
        """Return per-GPU chunk layout + resident list ptrs + peer-access matrix."""
        try:
            engine = self._engine
            if not hasattr(engine, "index") or engine.index is None:
                return {"status": "error", "message": "No index loaded"}

            resources = getattr(engine, "_gpu_resources", None) or []
            devices = getattr(engine, "_gpu_device_ids", None) or []
            shards = self._get_shards()
            n_shards = len(shards)
            if n_shards == 0:
                return {"status": "error", "message": "No GPU shards available"}

            # Multi-GPU (IndexShardsIVF): resources/devices are 1:1 with shards.
            # Single-GPU (single GpuIndexIVFFlat): may have 1 resources/1 device.
            # Fall back to [0] * n_shards if unavailable.
            if not devices:
                devices = [0] * n_shards
            if not resources:
                resources = [None] * n_shards
            if len(resources) < n_shards:
                resources = list(resources) + [None] * (n_shards - len(resources))
            if len(devices) < n_shards:
                devices = list(devices) + [0] * (n_shards - len(devices))

            from ..gpu_wrappers import (
                get_chunk_info,
                get_resident_list_ptrs,
                downcast_index,
            )

            # Build per-shard activation score (by list_id) from the existing
            # flat-vector accessor. Activation score per chunk is then the sum
            # of resident lists' probe counts (planner can reweight later).
            def _activation_map(shard_index_typed) -> Dict[int, float]:
                if not hasattr(shard_index_typed, "getActivationStatsFlatVector"):
                    return {}
                raw = self._u64_vector_to_list(
                    shard_index_typed.getActivationStatsFlatVector()
                )
                m: Dict[int, float] = {}
                # Layout: [list_id, probe_count, load_count, last_probe_ts] x nlist
                n = len(raw)
                for i in range(0, n, 4):
                    if i + 3 < n:
                        lid = int(raw[i])
                        probe = float(raw[i + 1])
                        # Use probe_count as the default score; planner is free
                        # to switch to load_count / last_probe_ts later via its
                        # own config (kept simple here for protocol stability).
                        m[lid] = probe
                return m

            def _snapshot_shard(i: int):
                res = resources[i] if i < len(resources) else None
                dev = int(devices[i]) if i < len(devices) else 0
                shard_typed = downcast_index(shards[i]) or shards[i]

                # Chunks (pool mutex held internally by getChunkInfo).
                chunks = get_chunk_info(res, dev) if res is not None else []
                # Resident lists (evictionMutex_ held by C++ method).
                resident = get_resident_list_ptrs(shard_typed)
                act_scores = _activation_map(shard_typed)

                # Attribute each resident list to its owning chunk via range
                # lookup. O(len(resident) * log(#chunks)) with sorted bases.
                sorted_chunks = sorted(
                    range(len(chunks)),
                    key=lambda k: chunks[k]["base"],
                )
                # Precompute bases for bisect.
                import bisect
                bases = [chunks[k]["base"] for k in sorted_chunks]

                # Augment each chunk with list_ids / list_bytes / activation_score
                for c in chunks:
                    c["list_ids"] = []
                    c["list_bytes"] = []
                    c["activation_score"] = 0.0

                for entry in resident:
                    ptr = int(entry["gpu_ptr"])
                    if not bases:
                        continue
                    # Find chunk whose [base, base + total_bytes) contains ptr
                    idx = bisect.bisect_right(bases, ptr) - 1
                    if idx < 0:
                        continue
                    chunk_slot = sorted_chunks[idx]
                    chunk = chunks[chunk_slot]
                    chunk_end = chunk["base"] + chunk["total_bytes"]
                    if ptr >= chunk_end:
                        continue  # gap between chunks; not a valid attribution
                    chunk["list_ids"].append(int(entry["list_id"]))
                    chunk["list_bytes"].append(int(entry["bytes"]))
                    chunk["activation_score"] += float(
                        act_scores.get(int(entry["list_id"]), 0.0)
                    )

                pool_total = sum(c["total_bytes"] for c in chunks)
                pool_free = sum(c["free_bytes"] for c in chunks)
                # Best-effort fixed overhead: temp memory, persistent
                # non-IVF metadata, and pinned oversized lists. This mirrors
                # MemInfo.fixed_size while keeping elastic pool bytes separate.
                fixed_bytes = 0
                if res is not None and hasattr(res, "getPreallocPoolStatsForDevice"):
                    try:
                        ps = res.getPreallocPoolStatsForDevice(dev)
                        fixed_bytes = (
                            int(getattr(ps, "reservedBytes", 0))
                            + int(getattr(ps, "fixedDeviceBytes", 0))
                        )
                        if hasattr(res, "getPinnedOversizedBytes"):
                            fixed_bytes += int(res.getPinnedOversizedBytes(dev))
                    except Exception:
                        fixed_bytes = 0
                return {
                    "device_id": dev,
                    "pool_total_bytes": int(pool_total),
                    "pool_free_bytes": int(pool_free),
                    "fixed_bytes": int(fixed_bytes),
                    "chunks": chunks,
                }

            # Hold engine._search_lock for the whole snapshot so no
            # concurrent search/build/migrate mutates the view mid-walk
            # (INV-4). Per-shard locks (evictionMutex_, pool mutex) are
            # acquired internally and are short-lived.
            layout: Dict[str, Any] = {}
            with self._maintenance_lock() as acquired:
                if not self._maintenance_lock_acquired(acquired):
                    return {
                        "status": "error",
                        "message": "maintenance writer lock timeout",
                    }
                for i in range(n_shards):
                    layout[str(i)] = _snapshot_shard(i)

            # Peer-access matrix — best-effort via torch.cuda. INV-7: planner
            # must work regardless of NVLink availability, so failure to
            # detect simply yields a False matrix (planner falls back to CPU
            # path cost estimates).
            n = n_shards
            peer_matrix = [[False] * n for _ in range(n)]
            try:
                import torch  # type: ignore
                if torch.cuda.is_available():
                    for a in range(n):
                        dev_a = int(devices[a])
                        peer_matrix[a][a] = True
                        for b in range(n):
                            if a == b:
                                continue
                            dev_b = int(devices[b])
                            try:
                                peer_matrix[a][b] = bool(
                                    torch.cuda.can_device_access_peer(dev_a, dev_b)
                                )
                            except Exception:
                                peer_matrix[a][b] = False
            except Exception as e:
                logger.info(
                    "[get_pool_layout] peer-access probe failed: %s (assume False)",
                    e,
                )

            layout["__meta__"] = {
                "peer_access_matrix": peer_matrix,
                "device_ids": [int(d) for d in devices[:n_shards]],
            }
            return {"status": "success", "layout": layout}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ------------------------------------------------------------------ #
    # Phase 4 T-H: cold-list eviction (coordinated-shrink Phase-1 executor)
    # ------------------------------------------------------------------ #
    #
    # Input shape (matches ShrinkPlan.per_gpu[*].evict_list_ids semantics):
    #     {"evictions": {"<gpu_index>": [list_id, ...], ...}}
    #
    # Holds engine._search_lock so the eviction batch is atomic w.r.t.
    # concurrent search/build paths (INV-4). Per-GPU loop continues on
    # individual failures so the response carries a complete picture; the
    # connector decides whether any failure aborts the orchestration step
    # (INV-3 strong-sync).
    def _cmd_coordinated_shrink_evict_lists(
        self, evictions
    ):
        try:
            engine = self._engine
            if not hasattr(engine, "index") or engine.index is None:
                return {"status": "error", "message": "No index loaded"}

            shards = self._get_shards()
            n_shards = len(shards)
            if n_shards == 0:
                return {"status": "error", "message": "No GPU shards available"}

            per_gpu_result = {}
            failed = []
            total_bytes = 0
            n_evicted = 0

            with self._maintenance_lock() as acquired:
                if not self._maintenance_lock_acquired(acquired):
                    return {
                        "status": "error",
                        "message": "maintenance writer lock timeout",
                    }
                for gpu_key, lids in (evictions or {}).items():
                    try:
                        gpu_idx = int(gpu_key)
                    except (TypeError, ValueError):
                        failed.append({
                            "gpu_index": gpu_key,
                            "list_id": None,
                            "reason": "bad gpu_key",
                        })
                        continue
                    if gpu_idx < 0 or gpu_idx >= n_shards:
                        failed.append({
                            "gpu_index": gpu_idx,
                            "list_id": None,
                            "reason": f"gpu_idx out of range (n_shards={n_shards})",
                        })
                        continue
                    shard = shards[gpu_idx]
                    if not hasattr(shard, "evictCentroidToCpu"):
                        failed.append({
                            "gpu_index": gpu_idx,
                            "list_id": None,
                            "reason": "shard lacks evictCentroidToCpu",
                        })
                        continue
                    g_bytes = 0
                    g_count = 0
                    for raw_lid in (lids or []):
                        try:
                            lid = int(raw_lid)
                            # Route through gpu_wrappers.evict_ivf_lists so the
                            # observability swap hook sees admin-triggered evicts.
                            from ..gpu_wrappers import evict_ivf_lists
                            freed = int(evict_ivf_lists(shard, lid))
                        except Exception as exc:
                            failed.append({
                                "gpu_index": gpu_idx,
                                "list_id": int(raw_lid)
                                if isinstance(raw_lid, (int, float))
                                else None,
                                "reason": str(exc),
                            })
                            continue
                        g_bytes += freed
                        g_count += 1
                    per_gpu_result[str(gpu_idx)] = {
                        "bytes_evicted": int(g_bytes),
                        "n_evicted": int(g_count),
                    }
                    total_bytes += g_bytes
                    n_evicted += g_count

            return {
                "status": "success",
                "result": {
                    "per_gpu": per_gpu_result,
                    "total_bytes_evicted": int(total_bytes),
                    "n_evicted": int(n_evicted),
                    "failed": failed,
                },
            }
        except Exception as e:
            return {"status": "error", "message": str(e)}

    # ------------------------------------------------------------------ #
    # Phase 4 T-I: per-list inter-GPU migration (Phase-2 executor)
    # ------------------------------------------------------------------ #
    #
    # Input shape (matches ShrinkPlan.migrations[*].to_dict()):
    #     {"migrations": [
    #         {"list_id": int, "src_gpu": int, "dst_gpu": int, "bytes": int},
    #         ...
    #     ]}
    #
    # Per migration: src.migrateListTo(lid, dst); IndexShardsIVF.setListShard
    # is invoked when the wrapper exposes the mapping API so search dispatch
    # remains correct. Holds engine._search_lock (INV-4) for the whole batch
    # — migrateListTo touches both src/dst GPU state and is NOT thread-safe
    # against concurrent search.
    #
    # Failure semantics: stop on first failure to bound partial-state damage
    # and report the completed prefix so the orchestrator can either retry
    # the remainder or roll forward by re-planning. (INV-3: strong sync —
    # SHM write happens only when the connector receives success.)
    def _cmd_coordinated_shrink_migrate(
        self, migrations
    ):
        try:
            engine = self._engine
            if not hasattr(engine, "index") or engine.index is None:
                return {"status": "error", "message": "No index loaded"}

            shards = self._get_shards()
            n_shards = len(shards)
            if n_shards == 0:
                return {"status": "error", "message": "No GPU shards available"}

            shards_index = self._get_shards_index()  # may be None on single-GPU

            # Defensive: even if migrations is empty, return a clean ACK so
            # the orchestrator can short-circuit cleanly.
            if not migrations:
                return {
                    "status": "success",
                    "result": {
                        "completed": [],
                        "failed": [],
                        "bytes_transferred": 0,
                        "nvlink_transfers": 0,
                        "cpu_fallbacks": 0,
                    },
                }

            # Probe peer-access on demand (best-effort, single torch import).
            try:
                import torch  # type: ignore
                _torch_cuda = torch.cuda.is_available()
            except Exception:
                _torch_cuda = False

            completed = []
            skipped = []
            failed = []
            total_bytes = 0
            nvlink = 0
            cpu_fb = 0

            with self._maintenance_lock() as acquired:
                if not self._maintenance_lock_acquired(acquired):
                    return {
                        "status": "error",
                        "message": "maintenance writer lock timeout",
                    }
                # The layout snapshot and this mutation are separate RPCs.
                # Searches between them may legitimately evict a planned
                # donor list (and Phase-1 eviction may do the same when a
                # transitioning chunk appears in two snapshot rows).  Such a
                # list no longer contributes GPU residency and therefore no
                # longer needs balancing.  Filter it under the same writer
                # lock instead of turning harmless snapshot staleness into a
                # failed global budget transaction.
                executable = []
                try:
                    import faiss as _faiss
                except Exception:
                    _faiss = None
                evicted_by_source = {}
                if _faiss is not None and hasattr(_faiss, "get_evicted_lists"):
                    for step in migrations:
                        try:
                            src_g = int(step["src_gpu"])
                            if 0 <= src_g < n_shards and src_g not in evicted_by_source:
                                evicted_by_source[src_g] = {
                                    int(x) for x in _faiss.get_evicted_lists(shards[src_g])
                                }
                            lid = int(step["list_id"])
                        except Exception:
                            executable.append(step)
                            continue
                        if lid in evicted_by_source.get(src_g, set()):
                            skipped.append({
                                "list_id": lid,
                                "src_gpu": src_g,
                                "dst_gpu": int(step.get("dst_gpu", src_g)),
                                "bytes": 0,
                                "path": "source_already_cpu",
                            })
                        else:
                            executable.append(step)
                else:
                    executable = list(migrations)

                preflight_failed = self._preflight_coordinated_migrations(
                    executable, shards, shards_index
                )
                if preflight_failed:
                    return {
                        "status": "partial",
                        "message": (
                            f"{len(preflight_failed)} migration preflight "
                            "failure(s); no GPU state changed"
                        ),
                        "result": {
                            "completed": [],
                            "skipped": skipped,
                            "failed": preflight_failed,
                            "bytes_transferred": 0,
                            "nvlink_transfers": 0,
                            "cpu_fallbacks": 0,
                        },
                    }
                for step in executable:
                    try:
                        lid = int(step["list_id"])
                        src_g = int(step["src_gpu"])
                        dst_g = int(step["dst_gpu"])
                    except (KeyError, TypeError, ValueError) as exc:
                        failed.append({
                            "step": step,
                            "reason": f"malformed migration step: {exc}",
                        })
                        break
                    if src_g == dst_g:
                        # No-op; record as completed with zero bytes.
                        completed.append({
                            "list_id": lid, "src_gpu": src_g, "dst_gpu": dst_g,
                            "bytes": 0, "path": "noop",
                        })
                        continue
                    if not (0 <= src_g < n_shards and 0 <= dst_g < n_shards):
                        failed.append({
                            "step": dict(step),
                            "reason": f"gpu index out of range (n_shards={n_shards})",
                        })
                        break
                    src = shards[src_g]
                    dst = shards[dst_g]
                    if not hasattr(src, "migrateListTo"):
                        failed.append({
                            "step": dict(step),
                            "reason": "src shard lacks migrateListTo",
                        })
                        break
                    try:
                        moved_bytes = int(src.migrateListTo(lid, dst))
                    except Exception as exc:
                        failed.append({
                            "step": dict(step),
                            "reason": str(exc),
                        })
                        break
                    if moved_bytes <= 0:
                        failed.append({
                            "step": dict(step),
                            "reason": (
                                "migrateListTo moved 0 bytes for a non-noop "
                                "migration; owner mapping not updated"
                            ),
                        })
                        break
                    # Update list_to_shard_ on the wrapper so future evict /
                    # load / search dispatch reaches the new owner.
                    try:
                        if shards_index is not None:
                            shards_index.setListShard(lid, dst_g)
                        self._update_python_list_owner(lid, src_g, dst_g)
                    except Exception as exc:
                        rollback = self._rollback_migrated_list(
                            lid, src_g, dst_g, shards, shards_index
                        )
                        failed.append({
                            "step": dict(step),
                            "reason": (
                                "migrateListTo OK but owner map update "
                                "failed: " + str(exc)
                            ),
                            "rollback": rollback,
                        })
                        break
                    # Classify path for stats (best-effort).
                    path = "unknown"
                    if _torch_cuda:
                        try:
                            src_dev = int(getattr(src, "getDevice", lambda: src_g)())
                            dst_dev = int(getattr(dst, "getDevice", lambda: dst_g)())
                            if torch.cuda.can_device_access_peer(src_dev, dst_dev):
                                nvlink += 1
                                path = "nvlink"
                            else:
                                cpu_fb += 1
                                path = "cpu_staging"
                        except Exception:
                            cpu_fb += 1
                            path = "cpu_staging"
                    else:
                        cpu_fb += 1
                        path = "cpu_staging"
                    completed.append({
                        "list_id": lid, "src_gpu": src_g, "dst_gpu": dst_g,
                        "bytes": moved_bytes, "path": path,
                    })
                    total_bytes += moved_bytes

            result = {
                "completed": completed,
                "skipped": skipped,
                "failed": failed,
                "bytes_transferred": int(total_bytes),
                "nvlink_transfers": int(nvlink),
                "cpu_fallbacks": int(cpu_fb),
            }
            if failed:
                return {
                    "status": "partial",
                    "message": (
                        f"{len(failed)} migration(s) failed; "
                        f"completed={len(completed)}"
                    ),
                    "result": result,
                }
            return {"status": "success", "result": result}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _preflight_coordinated_migrations(
        self,
        migrations: list,
        shards: list,
        shards_index,
    ) -> list:
        """Validate routing metadata before any physical list migration.

        Once ``migrateListTo`` succeeds, the source shard no longer owns the
        list. Failing later in the routing-map update would leave search
        dispatch pointed at freed source data, so all deterministic metadata
        errors must be caught before the first GPU mutation.
        """
        failed = []
        n_shards = len(shards)
        seen = set()
        engine = self._engine
        mapping = getattr(engine, "_list_to_shard", None)
        per_shard = getattr(engine, "_list_ids_per_shard", None)

        for step in migrations or []:
            try:
                lid = int(step["list_id"])
                src_g = int(step["src_gpu"])
                dst_g = int(step["dst_gpu"])
            except (KeyError, TypeError, ValueError) as exc:
                failed.append({
                    "step": step,
                    "reason": f"malformed migration step: {exc}",
                })
                break

            if src_g == dst_g:
                continue
            if lid in seen:
                failed.append({
                    "step": dict(step),
                    "reason": f"duplicate migration for list {lid}",
                })
                break
            seen.add(lid)
            if not (0 <= src_g < n_shards and 0 <= dst_g < n_shards):
                failed.append({
                    "step": dict(step),
                    "reason": f"gpu index out of range (n_shards={n_shards})",
                })
                break
            if n_shards > 1 and shards_index is None:
                failed.append({
                    "step": dict(step),
                    "reason": (
                        "IndexShardsIVF.setListShard is unavailable; "
                        "cross-GPU migration would make routing stale"
                    ),
                })
                break
            if not hasattr(shards[src_g], "migrateListTo"):
                failed.append({
                    "step": dict(step),
                    "reason": "src shard lacks migrateListTo",
                })
                break
            if mapping is not None and len(mapping) > 0:
                if not (0 <= lid < len(mapping)):
                    failed.append({
                        "step": dict(step),
                        "reason": (
                            f"engine._list_to_shard missing list {lid} "
                            f"(size={len(mapping)})"
                        ),
                    })
                    break
                if int(mapping[lid]) != src_g:
                    failed.append({
                        "step": dict(step),
                        "reason": (
                            f"python owner map has list {lid} on GPU "
                            f"{int(mapping[lid])}, expected {src_g}"
                        ),
                    })
                    break
            if per_shard is not None and len(per_shard) > 0:
                if len(per_shard) <= max(src_g, dst_g):
                    failed.append({
                        "step": dict(step),
                        "reason": (
                            "engine._list_ids_per_shard missing source or "
                            f"destination shard (size={len(per_shard)})"
                        ),
                    })
                    break
                if lid not in per_shard[src_g]:
                    failed.append({
                        "step": dict(step),
                        "reason": (
                            f"list {lid} absent from source shard {src_g} "
                            "python owner set"
                        ),
                    })
                    break
                if lid in per_shard[dst_g]:
                    failed.append({
                        "step": dict(step),
                        "reason": (
                            f"list {lid} already present in destination "
                            f"shard {dst_g} python owner set"
                        ),
                    })
                    break
        return failed

    def _rollback_migrated_list(
        self,
        list_id: int,
        src_gpu: int,
        dst_gpu: int,
        shards: list,
        shards_index,
    ) -> Dict[str, Any]:
        """Best-effort rollback for a physically moved list whose routing failed."""
        lid = int(list_id)
        src_g = int(src_gpu)
        dst_g = int(dst_gpu)
        errors = []
        moved_back = 0
        try:
            moved_back = int(shards[dst_g].migrateListTo(lid, shards[src_g]))
        except Exception as exc:
            errors.append(f"physical rollback failed: {exc}")

        if moved_back > 0:
            if shards_index is not None:
                try:
                    shards_index.setListShard(lid, src_g)
                except Exception as exc:
                    errors.append(f"setListShard rollback failed: {exc}")
            try:
                self._update_python_list_owner(lid, dst_g, src_g)
            except Exception as exc:
                errors.append(f"python owner rollback failed: {exc}")

        return {
            "status": "success" if moved_back > 0 and not errors else "failed",
            "bytes_transferred": int(moved_back),
            "errors": errors,
        }

    # NOTE: T-Q: thin RPC wrapper around engine.compact().
    # Accepts the same five tuning knobs as the engine method; defaults
    # match the engine defaults so callers may omit any of them.
    def _cmd_compact(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Trigger unified intra+inter chunk compaction.

        Message fields (all optional):
          - ``gpu_id``           : int or None (None = every shard).
          - ``max_bytes_moved``  : int budget (default 256 MiB).
          - ``drain_threshold``  : float ∈ (0, 1] (default 0.5).
          - ``max_drain_chunks`` : int (default 4).
          - ``skip_if_qps_above``: float or None (default None).
        """
        try:
            engine = self._engine
            if not hasattr(engine, "compact"):
                return {
                    "status": "error",
                    "message": "Engine does not support compact",
                }
            results = engine.compact(
                gpu_id=message.get("gpu_id", None),
                max_bytes_moved=int(message.get(
                    "max_bytes_moved", 256 * 1024 * 1024
                )),
                drain_threshold=float(message.get("drain_threshold", 0.5)),
                max_drain_chunks=int(message.get("max_drain_chunks", 4)),
                skip_if_qps_above=message.get("skip_if_qps_above", None),
            )
            return {"status": "success", "results": results}
        except Exception as e:
            return {"status": "error", "message": str(e)}

    def _cmd_get_budget_operation(self, command_id: str) -> Dict[str, Any]:
        """Query a command without reissuing any GPU work after response loss.

        Receipts belong to this live engine instance. A restarted engine has
        no record and returns UNKNOWN; it must never replay an old success.
        """
        with self._budget_operations_lock:
            row = self._budget_operations.get(command_id)
            if row is None:
                return {"status": "success", "operation_state": "UNKNOWN",
                        "command_id": command_id}
            return {"status": "success", "command_id": command_id,
                    "operation_state": row["state"],
                    "response": copy.deepcopy(row.get("response"))}

    def _cmd_set_budget(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Execute a command ID once and retain its result until engine exit."""
        message = dict(message)
        command_id = str(message.get("command_id") or uuid.uuid4().hex)
        message["command_id"] = command_id
        binding = json.dumps(message, sort_keys=True, separators=(",", ":"))
        with self._budget_operations_lock:
            previous = self._budget_operations.get(command_id)
            if previous is not None:
                if previous["binding"] != binding:
                    return {"status": "error", "message": "budget command_id reused with different parameters"}
                if previous["state"] == "FINISHED":
                    return copy.deepcopy(previous["response"])
                return {"status": "pending", "operation_state": "RUNNING",
                        "command_id": command_id}
            self._budget_operations[command_id] = {"binding": binding, "state": "RUNNING"}
        try:
            response = self._execute_budget_operation(message)
        except Exception as exc:
            response = {"status": "error", "message": str(exc), "command_id": command_id}
        with self._budget_operations_lock:
            self._budget_operations[command_id].update(
                state="FINISHED", response=copy.deepcopy(response))
        return response

    def _execute_budget_operation(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Set memory budget on ALL GPU devices via per-device MemInfoBlock SHM.

        The server writes total_size to every device's SHM, then polls each
        device's ShmControlBlock for convergence. This provides a single
        control-plane entry point for multi-GPU budget changes — InfUMA
        sends one socket command instead of writing N per-device SHMs.

        MUB clamp is NOT applied here; C++ pollLoop handles expand-path
        clamping at upperBound_ (T-5) and reports Partial.

        Message fields:
          - ``new_total_bytes`` (int, required): per-device budget in bytes.
          - ``timeout_ms``      (int, optional): per-device convergence
            timeout, default 2000.
        """
        new_total_bytes = message.get("new_total_bytes")
        if new_total_bytes is None:
            return {"status": "error", "message": "new_total_bytes is required"}
        new_total_bytes = int(new_total_bytes)
        timeout_ms = int(message.get("timeout_ms", 2000))
        force = bool(message.get("force", False))
        force_writer_timeout_ms = int(
            message.get("force_writer_timeout_ms", 5000)
        )
        writer_timeout_ms = int(
            message.get("writer_timeout_ms", force_writer_timeout_ms)
        )
        force_timeout_ms = int(message.get("force_timeout_ms", 10000))
        effect_timeout_ms = int(message.get("effect_timeout_ms", 120000))
        if not 1 <= effect_timeout_ms <= 600000:
            return {
                "status": "error",
                "message": "effect_timeout_ms must be in [1, 600000]",
            }
        tolerance_bytes = int(message.get("tolerance_bytes", 64 * 1024 * 1024))
        command_id = str(message.get("command_id") or uuid.uuid4().hex)

        engine = self._engine
        devices = getattr(engine, "_gpu_device_ids", None) or []
        if not devices:
            return {
                "status": "success",
                "per_device": {},
                "n_ok": 0,
                "n_total": 0,
                "force": {"status": "not_requested"},
                "rollback": {"status": "not_needed"},
                "terminal": self._budget_effect_terminal(
                    command_id=command_id,
                    requested_budget=new_total_bytes,
                    devices=[],
                    previous_budgets={},
                    per_device={},
                    is_shrink_request=False,
                    reason="managed GPU device inventory is empty",
                ),
            }

        force_result: Dict[str, Any] = {"status": "not_requested"}
        rollback_result: Optional[Dict[str, Any]] = None
        profile_t0_ns = time.monotonic_ns()
        profile_lock_start_ns = profile_t0_ns
        profile_lock_wait_ns = 0
        profile_is_shrink = False
        effect_context: Optional[Dict[str, Any]] = None
        effect_proof: Optional[Dict[str, Any]] = None

        with self._maintenance_lock(
            timeout_s=writer_timeout_ms / 1000.0
        ) as acquired:
            profile_lock_wait_ns = time.monotonic_ns() - profile_lock_start_ns
            if not self._maintenance_lock_acquired(acquired):
                per_device = self._budget_writer_timeout_results(
                    devices, new_total_bytes, writer_timeout_ms
                )
                if force:
                    force_result = {
                        "status": "writer_timeout",
                        "writer_timeout_ms": writer_timeout_ms,
                    }
            else:
                previous_budgets = self._read_budget_from_devices(devices)
                is_shrink_request = self._budget_request_has_shrink_semantics(
                    devices,
                    previous_budgets,
                    new_total_bytes,
                    tolerance_bytes,
                )
                profile_is_shrink = bool(is_shrink_request)
                generation = self._next_budget_effect_generation()
                effect_context, effect_error = self._begin_native_budget_effect(
                    devices=devices,
                    requested_budget=new_total_bytes,
                    generation=generation,
                )
                if effect_error:
                    return self._budget_effect_preflight_failure_response(
                        command_id=command_id,
                        requested_budget=new_total_bytes,
                        devices=devices,
                        previous_budgets=previous_budgets,
                        is_shrink_request=is_shrink_request,
                        reason=effect_error,
                        observed=(effect_context or {}).get("observed", {}),
                    )
                if is_shrink_request:
                    pre_shrink = self._prepare_native_budget_shrink_locked(
                        context=effect_context,
                        timeout_ms=effect_timeout_ms,
                    )
                    if not pre_shrink.get("ready", False):
                        return self._budget_effect_preflight_failure_response(
                            command_id=command_id,
                            requested_budget=new_total_bytes,
                            devices=devices,
                            previous_budgets=previous_budgets,
                            is_shrink_request=True,
                            reason=str(pre_shrink.get(
                                "reason", "native pre-shrink preparation failed"
                            )),
                            observed=(effect_context or {}).get("observed", {}),
                        )
                    effect_context["pre_shrink"] = pre_shrink
                write_errors = self._write_budget_to_devices(
                    devices, new_total_bytes
                )
                per_device = self._poll_devices_budget(
                    devices,
                    new_total_bytes,
                    timeout_ms,
                    write_errors,
                    accept_shrink_actual=is_shrink_request,
                    tolerance_bytes=tolerance_bytes,
                )

                if self._budget_results_may_apply_later(per_device):
                    if is_shrink_request:
                        rollback_result = self._keep_pending_budget_target(
                            reason="pending_shrink_kept",
                            per_device=per_device,
                        )
                        if force:
                            force_result = {
                                "status": "partial",
                                "reason": "pending_shrink_kept",
                                "force_timeout_ms": force_timeout_ms,
                            }
                    else:
                        rollback_result = self._rollback_budget_target_locked(
                            devices,
                            previous_budgets,
                            timeout_ms=max(timeout_ms, 1000),
                            reason="initial_timeout",
                        )
                elif force:
                    if self._budget_results_need_force(
                        per_device, new_total_bytes, tolerance_bytes
                    ):
                        force_result = {"status": "running"}

                        # C++ pollLoop correlates only by MemInfo.total_size.
                        # If the previous soft attempt already observed this
                        # exact target as PARTIAL, rewriting the same value may
                        # not create a new epoch. Use a one-chunk nudge followed
                        # by the real target to force a fresh observation while
                        # the writer lock keeps new searches and list-load work
                        # out of the pool. Shrink nudge must move down, never
                        # up, otherwise force-shrink briefly becomes an expand
                        # request and causes budget oscillation.
                        if is_shrink_request:
                            nudge_budget = max(
                                0, new_total_bytes - tolerance_bytes - 1
                            )
                        else:
                            nudge_budget = new_total_bytes + tolerance_bytes + 1
                        nudge_errors = self._write_budget_to_devices(
                            devices, nudge_budget
                        )
                        nudge_results = self._poll_devices_budget(
                            devices,
                            nudge_budget,
                            min(max(200, force_timeout_ms // 5), 1000),
                            nudge_errors,
                            accept_shrink_actual=is_shrink_request,
                            tolerance_bytes=tolerance_bytes,
                        )
                        if self._budget_results_may_apply_later(nudge_results):
                            if is_shrink_request:
                                write_errors = self._write_budget_to_devices(
                                    devices, new_total_bytes
                                )
                                per_device = self._poll_devices_budget(
                                    devices,
                                    new_total_bytes,
                                    force_timeout_ms,
                                    write_errors,
                                    accept_shrink_actual=True,
                                    tolerance_bytes=tolerance_bytes,
                                )
                                rollback_result = (
                                    self._keep_pending_budget_target(
                                        reason="pending_force_shrink_kept",
                                        per_device=per_device,
                                    )
                                )
                            else:
                                rollback_result = (
                                    self._rollback_budget_target_locked(
                                        devices,
                                        previous_budgets,
                                        timeout_ms=max(timeout_ms, 1000),
                                        reason="force_nudge_timeout",
                                    )
                                )
                            force_result = (
                                {
                                    "status": "completed"
                                    if not self._budget_results_need_force(
                                        per_device,
                                        new_total_bytes,
                                        tolerance_bytes,
                                    )
                                    else "partial",
                                    "force_timeout_ms": force_timeout_ms,
                                }
                            )
                        else:
                            write_errors = self._write_budget_to_devices(
                                devices, new_total_bytes
                            )
                            per_device = self._poll_devices_budget(
                                devices,
                                new_total_bytes,
                                force_timeout_ms,
                                write_errors,
                                accept_shrink_actual=is_shrink_request,
                                tolerance_bytes=tolerance_bytes,
                            )
                            if self._budget_results_may_apply_later(per_device):
                                if is_shrink_request:
                                    rollback_result = (
                                        self._keep_pending_budget_target(
                                            reason="pending_force_shrink_kept",
                                            per_device=per_device,
                                        )
                                    )
                                else:
                                    rollback_result = (
                                        self._rollback_budget_target_locked(
                                            devices,
                                            previous_budgets,
                                            timeout_ms=max(timeout_ms, 1000),
                                            reason="force_timeout",
                                        )
                                    )
                            force_result = {
                                "status": "completed"
                                if not self._budget_results_need_force(
                                    per_device, new_total_bytes, tolerance_bytes
                                )
                                else "partial",
                                "force_timeout_ms": force_timeout_ms,
                            }
                    else:
                        force_result = {"status": "not_needed"}

                if all(
                    self._budget_result_is_exact(
                        per_device.get(str(device), {}), new_total_bytes
                    )
                    for device in devices
                ):
                    effect_proof = self._finish_native_budget_effect_locked(
                        context=effect_context,
                        timeout_ms=effect_timeout_ms,
                    )
                else:
                    self._cancel_native_budget_effect(effect_context)

        if (
            rollback_result is not None
            and force
            and rollback_result.get("status") != "not_needed"
        ):
            force_result = {
                "status": "rolled_back",
                "reason": rollback_result.get("reason", "timeout"),
            }

        n_ok = sum(
            1
            for r in per_device.values()
            if self._budget_result_is_exact(r, new_total_bytes)
        )
        terminal = self._budget_effect_terminal(
            command_id=command_id,
            requested_budget=new_total_bytes,
            devices=devices,
            previous_budgets=previous_budgets
            if "previous_budgets" in locals()
            else {},
            per_device=per_device,
            is_shrink_request=profile_is_shrink,
            effect_proof=effect_proof,
        )
        response = {
            "status": "success",
            "per_device": per_device,
            "n_ok": n_ok,
            "n_total": len(devices),
            "force": force_result,
            "rollback": rollback_result or {"status": "not_needed"},
            "terminal": terminal,
        }
        _scale_profile_event(
            "faiss_socket",
            "socket_set_budget",
            requested_budget_bytes=int(new_total_bytes),
            timeout_ms=int(timeout_ms),
            force=bool(force),
            is_shrink=bool(profile_is_shrink),
            n_ok=int(n_ok),
            n_total=int(len(devices)),
            terminal_state=str(terminal["state"]),
            capacity_state=str(terminal["capacity_state"]),
            effect_generation=terminal["effect_generation"],
            pending_work=terminal["pending_work"],
            force_status=(force_result or {}).get("status"),
            rollback_status=(rollback_result or {"status": "not_needed"}).get("status"),
            lock_wait_ms=profile_lock_wait_ns / 1e6,
            total_ms=(time.monotonic_ns() - profile_t0_ns) / 1e6,
        )
        return response

    def _next_budget_effect_generation(self) -> int:
        with self._budget_effect_generation_lock:
            self._budget_effect_generation += 1
            if self._budget_effect_generation >= (1 << 63):
                self._budget_effect_generation = 1
            return int(self._budget_effect_generation)

    def _begin_native_budget_effect(
        self,
        *,
        devices: list,
        requested_budget: int,
        generation: int,
    ) -> tuple:
        """Arm the same native barrier generation on every homogeneous shard."""
        normalized_devices = [int(device) for device in devices]
        shards = self._get_shards()
        context: Dict[str, Any] = {
            "generation": int(generation),
            "target_bytes": int(requested_budget),
            "devices": normalized_devices,
            "shards": shards,
            "observed": {},
            "armed_shards": [],
            "full_residency_budget_bytes": dict(getattr(self._engine, "_cached_mub_per_device", None) or {}),
        }
        if len(set(normalized_devices)) != len(normalized_devices):
            return context, (
                "native effect device inventory contains duplicates: "
                f"{normalized_devices}"
            )
        if not normalized_devices or len(shards) != len(normalized_devices):
            return context, (
                "native effect shard/device inventory mismatch: "
                f"shards={len(shards)} devices={len(normalized_devices)}"
            )

        try:
            from faiss.gpu_pool_controller import get_pool_controller
        except Exception as exc:
            return context, f"pool controller binding unavailable: {exc}"

        for device in normalized_devices:
            try:
                ctrl = get_pool_controller(device)
                if ctrl is None:
                    raise RuntimeError("controller is missing")
                resources = getattr(self._engine, "_gpu_resources", None) or []
                shard_index = normalized_devices.index(device)
                if len(resources) == len(normalized_devices):
                    from ..gpu_wrappers import get_chunk_info
                    chunks = get_chunk_info(resources[shard_index], device)
                    actual = sum(int(chunk["total_bytes"]) for chunk in chunks)
                    available = sum(int(chunk["free_bytes"]) for chunk in chunks)
                    published_actual = int(ctrl.read_ctrl_block().actual_size_bytes)
                    if actual != published_actual:
                        raise RuntimeError(
                            "chunk inventory disagrees with published capacity: "
                            f"chunks={actual} control={published_actual}"
                        )
                else:
                    # Legacy/test engines without a resource inventory must
                    # actively refresh the controller, never reuse old free bytes.
                    fresh = ctrl.query()
                    actual = int(fresh["actual_size"])
                    available = int(fresh["available"])
                if actual < 0 or available < 0 or available > actual:
                    raise RuntimeError(
                        f"invalid actual/available snapshot: {actual}/{available}"
                    )
                context["observed"][device] = {
                    "actual_budget": actual,
                    "available_bytes": available,
                }
            except Exception as exc:
                return context, (
                    f"GPU {device} capacity snapshot unavailable before "
                    f"effect arm: {exc}"
                )

        try:
            from .. import gpu_wrappers
        except Exception as exc:
            return context, f"native effect wrapper import failed: {exc}"

        for shard_index, shard in enumerate(shards):
            try:
                armed = gpu_wrappers.begin_budget_effect(
                    shard, generation, requested_budget
                )
            except Exception as exc:
                armed = False
                error = f"native begin failed on shard {shard_index}: {exc}"
            else:
                error = (
                    f"native begin rejected shard {shard_index}: prior "
                    "resize work is pending or in flight"
                )
            if not armed:
                self._cancel_native_budget_effect(context)
                return context, error
            context["armed_shards"].append(shard_index)
        return context, ""

    @staticmethod
    def _budget_effect_preflight_failure_response(
        *,
        command_id: str,
        requested_budget: int,
        devices: list,
        previous_budgets: Dict[int, Optional[int]],
        is_shrink_request: bool,
        reason: str,
        observed: Dict[int, Dict[str, int]],
    ) -> Dict[str, Any]:
        per_device = {}
        for raw_device in devices:
            device = int(raw_device)
            row = observed.get(device, {})
            per_device[str(device)] = {
                "status": "FAILED",
                "actual_budget": int(row.get("actual_budget", 0)),
                "available_bytes": int(row.get("available_bytes", 0)),
                "error": reason,
            }
        normalized_devices = [int(device) for device in devices]
        return {
            "status": "success",
            "per_device": per_device,
            "n_ok": 0,
            "n_total": len(normalized_devices),
            "force": {"status": "not_requested"},
            "rollback": {"status": "not_needed"},
            "terminal": {
                "schema": "faiss.budget-effect-terminal.v1",
                "command_id": str(command_id),
                "requested_budget_bytes": int(requested_budget),
                "devices": normalized_devices,
                "capacity_state": "CAPACITY_FAILED",
                "state": "FAILED",
                "effect_generation": None,
                "pending_work": None,
                "reason": reason,
            },
        }

    @staticmethod
    def _cancel_native_budget_effect(context: Optional[Dict[str, Any]]) -> None:
        if not context:
            return
        try:
            from .. import gpu_wrappers
        except Exception:
            return
        generation = int(context.get("generation", 0))
        shards = context.get("shards", [])
        for shard_index in context.get("armed_shards", []):
            try:
                gpu_wrappers.cancel_budget_effect(
                    shards[int(shard_index)], generation
                )
            except Exception:
                logger.exception(
                    "failed to cancel native budget effect generation=%d "
                    "shard=%s",
                    generation,
                    shard_index,
                )

    @staticmethod
    def _read_native_budget_effect_states(
        context: Dict[str, Any]
    ) -> tuple:
        try:
            from .. import gpu_wrappers
        except Exception as exc:
            return [], f"native effect wrapper import failed: {exc}"
        generation = int(context["generation"])
        target = int(context["target_bytes"])
        states = []
        for shard_index, shard in enumerate(context["shards"]):
            try:
                state = gpu_wrappers.get_budget_effect_state(shard)
            except Exception as exc:
                return states, (
                    f"native effect snapshot failed on shard {shard_index}: {exc}"
                )
            if (
                int(state.get("generation", 0)) != generation
                or int(state.get("target_bytes", -1)) != target
                or not bool(state.get("armed", False))
            ):
                return states, (
                    f"native effect binding mismatch on shard {shard_index}: "
                    f"{state} expected_generation={generation} target={target}"
                )
            states.append(state)
        return states, ""

    def _await_native_budget_effect_idle(
        self,
        context: Dict[str, Any],
        timeout_ms: int,
    ) -> tuple:
        deadline = time.monotonic() + max(1, int(timeout_ms)) / 1000.0
        last_states = []
        while time.monotonic() < deadline:
            states, error = self._read_native_budget_effect_states(context)
            if error:
                return states, error
            last_states = states
            if states and all(
                int(state["pending_shrink_bytes"]) == 0
                and int(state["pending_fetch_bytes"]) == 0
                and int(state["worker_in_flight"]) == 0
                for state in states
            ):
                return states, ""
            time.sleep(0.01)
        return last_states, (
            "native resize-worker effect timeout: "
            f"generation={context['generation']} states={last_states}"
        )

    @staticmethod
    def _native_rebalance_options_for_shard(
        context: Dict[str, Any],
        shard_index: int,
        *,
        prepare_shrink: bool,
    ) -> Dict[str, Any]:
        device = int(context["devices"][shard_index])
        observed = context["observed"][device]
        actual = int(observed["actual_budget"])
        available = min(actual, max(0, int(observed["available_bytes"])))
        target = int(context["target_bytes"])
        if actual < 0:
            raise RuntimeError(
                f"GPU {device} has invalid pre-command budget {actual}"
            )

        # Preserve the measured free *ratio*, not the old absolute free bytes.
        # This makes 40->10 GiB keep (for example) 10% headroom instead of
        # carrying 4 GiB of unused space into the 10 GiB pool.
        reserve = min(
            target,
            (target * available + actual // 2) // actual if actual else 0,
        )
        full_budget = int((context.get("full_residency_budget_bytes") or {}).get(device, 0))
        if full_budget > 0 and target >= full_budget:
            # The engine's BFD footprint already includes packing headroom.
            # Scaling up transient free holes from a tiny pool can otherwise
            # leave lists on CPU even at the known full-residency endpoint.
            reserve = 0
        if target < actual:
            allocation_domain = "backing"
        elif target > actual:
            allocation_domain = "fresh"
        else:
            allocation_domain = None
        options: Dict[str, Any] = {
            "target_gpu_fill_fraction": 1.0,
            "reserve_bytes": reserve,
            "sort_by_frequency": True,
            "override_pool_total_bytes": target,
        }
        if allocation_domain is not None:
            options["allocation_domain"] = allocation_domain
        if prepare_shrink:
            if target >= actual:
                raise RuntimeError(
                    f"GPU {device} is not shrinking: {actual} -> {target}"
                )
            options.update({
                "allocation_domain": "backing",
                "promote_target_to_backing": True,
                "prepare_backing_extent_bytes": target,
            })
        return options

    def _prepare_native_budget_shrink_locked(
        self,
        *,
        context: Optional[Dict[str, Any]],
        timeout_ms: int,
    ) -> Dict[str, Any]:
        """Select and physically place the low-budget hot set before shrink."""
        if not context:
            return {"ready": False, "reason": "native effect was not armed"}
        shards = list(context.get("shards", []))
        devices = [int(device) for device in context.get("devices", [])]
        armed = [int(index) for index in context.get("armed_shards", [])]
        if (
            not shards
            or len(shards) != len(devices)
            or len(set(devices)) != len(devices)
            or armed != list(range(len(shards)))
        ):
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": "pre-shrink context is not an exact armed inventory",
            }

        states, error = self._await_native_budget_effect_idle(
            context, timeout_ms
        )
        if error:
            self._cancel_native_budget_effect(context)
            return {"ready": False, "reason": error, "states": states}

        target = int(context["target_bytes"])
        shrinking = [
            shard_index
            for shard_index, device in enumerate(devices)
            if target < int(context["observed"][device]["actual_budget"])
        ]
        if not shrinking:
            return {"ready": True, "skipped": True, "rebalance": []}

        start_ns = time.monotonic_ns()
        try:
            from .. import gpu_wrappers
            if getattr(
                gpu_wrappers,
                "GpuIndexIVFFlat_rebalanceWithExtentOptions",
                None,
            ) is None:
                raise RuntimeError(
                    "extent-aware rebalance SWIG shim is unavailable"
                )
            selected_shards = [shards[index] for index in shrinking]
            options = [
                self._native_rebalance_options_for_shard(
                    context, index, prepare_shrink=True
                )
                for index in shrinking
            ]
            rows = gpu_wrappers.rebalance_ivf_shards(
                selected_shards, options, include_timing=True
            )
            results = []
            for original_index, row in zip(shrinking, rows):
                if not isinstance(row, dict) or row.get("budget_estimated") is True:
                    raise RuntimeError(
                        f"shard {original_index} returned invalid pre-shrink "
                        f"rebalance result: {row!r}"
                    )
                results.append({"shard_index": original_index, **row})
        except Exception as exc:
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": f"native pre-shrink placement failed: {exc}",
            }

        elapsed_ms = (time.monotonic_ns() - start_ns) / 1.0e6
        if elapsed_ms > max(1, int(timeout_ms)):
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": "native pre-shrink placement exceeded effect timeout",
                "duration_ms": elapsed_ms,
            }
        return {
            "ready": True,
            "duration_ms": elapsed_ms,
            "rebalance": results,
        }

    def _finish_native_budget_effect_locked(
        self,
        *,
        context: Optional[Dict[str, Any]],
        timeout_ms: int,
    ) -> Dict[str, Any]:
        """Drain resize work, heat-rebalance under writer lock, then seal."""
        if not context:
            return {"ready": False, "reason": "native effect was not armed"}
        generation = int(context["generation"])
        shards = list(context.get("shards", []))
        devices = [int(device) for device in context.get("devices", [])]
        armed_shards = [
            int(index) for index in context.get("armed_shards", [])
        ]
        if (
            not shards
            or len(shards) != len(devices)
            or len(set(devices)) != len(devices)
            or armed_shards != list(range(len(shards)))
        ):
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": (
                    "native effect context is not an exact armed shard/device "
                    f"inventory: shards={len(shards)} devices={len(devices)} "
                    f"armed={armed_shards}"
                ),
            }
        deadline = time.monotonic() + max(1, int(timeout_ms)) / 1000.0

        def remaining_ms() -> int:
            return max(0, int((deadline - time.monotonic()) * 1000.0))

        states, error = self._await_native_budget_effect_idle(
            context, remaining_ms()
        )
        if error:
            self._cancel_native_budget_effect(context)
            return {"ready": False, "reason": error, "states": states}

        try:
            from .. import gpu_wrappers
            if getattr(
                gpu_wrappers,
                "GpuIndexIVFFlat_rebalanceWithExtentOptions",
                None,
            ) is None:
                raise RuntimeError(
                    "extent-aware rebalance SWIG shim is unavailable"
                )
            options_by_shard = [
                self._native_rebalance_options_for_shard(
                    context, shard_index, prepare_shrink=False
                )
                for shard_index in range(len(shards))
            ]
            rebalance_results = gpu_wrappers.rebalance_ivf_shards(
                shards, options_by_shard, include_timing=True
            )
            for shard_index, result in enumerate(rebalance_results):
                if not isinstance(result, dict):
                    raise RuntimeError(
                        f"shard {shard_index} returned invalid rebalance result"
                    )
                if result.get("budget_estimated") is True:
                    raise RuntimeError(
                        f"shard {shard_index} rebalance used an estimated budget"
                    )
        except Exception as exc:
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": f"native hotness rebalance failed: {exc}",
            }

        if remaining_ms() <= 0:
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": "native hotness rebalance exceeded effect timeout",
            }
        states, error = self._await_native_budget_effect_idle(
            context, remaining_ms()
        )
        if error:
            self._cancel_native_budget_effect(context)
            return {"ready": False, "reason": error, "states": states}

        try:
            for shard_index, shard in enumerate(shards):
                if not gpu_wrappers.complete_budget_effect(shard, generation):
                    raise RuntimeError(
                        f"native completion rejected shard {shard_index}"
                    )
        except Exception as exc:
            self._cancel_native_budget_effect(context)
            return {"ready": False, "reason": str(exc)}

        states, error = self._read_native_budget_effect_states(context)
        if error:
            self._cancel_native_budget_effect(context)
            return {"ready": False, "reason": error, "states": states}
        if not states or any(
            int(state["completed_generation"]) != generation
            or int(state["pending_shrink_bytes"]) != 0
            or int(state["pending_fetch_bytes"]) != 0
            or int(state["worker_in_flight"]) != 0
            for state in states
        ):
            self._cancel_native_budget_effect(context)
            return {
                "ready": False,
                "reason": "native completion snapshot is not exact",
                "states": states,
            }
        return {
            "ready": True,
            "generation": generation,
            "pending_work": 0,
            "states": states,
            "pre_shrink": context.get("pre_shrink"),
            "rebalance": rebalance_results,
        }

    @staticmethod
    def _budget_result_is_exact(
        result: Dict[str, Any], requested_budget: int
    ) -> bool:
        """True only for an exact, successful capacity observation.

        ``PARTIAL`` is data-safe but is not an allocation receipt. Likewise,
        a successful target whose observed capacity differs by even one byte
        cannot authorize another component to consume the alleged release.
        Budget-domain quantization must happen before this component command.
        """
        try:
            return (
                str(result.get("status", "FAILED")) == "SUCCESS"
                and int(result.get("actual_budget")) == int(requested_budget)
            )
        except (TypeError, ValueError):
            return False

    def _budget_effect_terminal(
        self,
        *,
        command_id: str,
        requested_budget: int,
        devices: list,
        previous_budgets: Dict[int, Optional[int]],
        per_device: Dict[str, Dict[str, Any]],
        is_shrink_request: bool,
        effect_proof: Optional[Dict[str, Any]] = None,
        reason: str = "",
    ) -> Dict[str, Any]:
        """Build the opaque, command-bound capacity/effect terminal receipt.

        Exact capacity is only the first phase. EFFECT_READY additionally
        requires the per-shard native generation barrier, zero pending/in-flight
        resize work, and successful synchronous LFU hotness rebalance.
        """
        normalized_devices = [int(device) for device in devices]
        expected_keys = {str(device) for device in normalized_devices}
        exact = bool(normalized_devices) and set(per_device) == expected_keys
        if exact:
            exact = all(
                self._budget_result_is_exact(
                    per_device[str(device)], requested_budget
                )
                for device in normalized_devices
            )

        capacity_state = "CAPACITY_CONVERGED" if exact else "CAPACITY_FAILED"
        state = "FAILED"
        effect_generation = None
        pending_work = None

        if exact and effect_proof and effect_proof.get("ready") is True:
            generation = effect_proof.get("generation")
            proof_pending = effect_proof.get("pending_work")
            if (
                isinstance(generation, int)
                and not isinstance(generation, bool)
                and generation > 0
                and proof_pending == 0
            ):
                state = "EFFECT_READY"
                effect_generation = int(generation)
                pending_work = 0
                reason = reason or (
                    "native resize work drained and LFU hotness rebalance "
                    "completed on every shard"
                )
            else:
                state = "CAPACITY_CONVERGED"
                reason = reason or "native effect proof is malformed"
        elif exact:
            state = "CAPACITY_CONVERGED"
            if is_shrink_request:
                direction = "shrink"
            else:
                known_previous = [
                    int(previous_budgets[device])
                    for device in normalized_devices
                    if previous_budgets.get(device) is not None
                ]
                if len(known_previous) != len(normalized_devices):
                    direction = "unknown"
                elif all(int(requested_budget) > value for value in known_previous):
                    direction = "expand"
                elif all(int(requested_budget) == value for value in known_previous):
                    direction = "no-op"
                else:
                    direction = "mixed"
            reason = reason or (
                str((effect_proof or {}).get("reason") or "")
                or f"native {direction} effect is not ready"
            )
        else:
            reason = reason or (
                "one or more managed devices did not publish exact SUCCESS"
            )

        return {
            "schema": "faiss.budget-effect-terminal.v1",
            "command_id": str(command_id),
            "requested_budget_bytes": int(requested_budget),
            "devices": normalized_devices,
            "capacity_state": capacity_state,
            "state": state,
            "effect_generation": effect_generation,
            "pending_work": pending_work,
            "reason": reason,
        }

    @staticmethod
    def _budget_request_is_shrink(
        previous_budgets: Dict[int, Optional[int]],
        new_total_bytes: int,
    ) -> bool:
        """Return True when this target only moves known devices downward.

        A timed-out shrink must remain the active target: writing the previous
        larger budget back turns a partially successful shrink into an expand
        race. Mixed per-device directions are treated conservatively because a
        rollback may still be required for the devices that were expanding.
        """
        known = [int(v) for v in previous_budgets.values() if v is not None]
        if not known:
            return False
        target = int(new_total_bytes)
        return any(target < prev for prev in known) and all(
            target <= prev for prev in known
        )

    def _budget_request_has_shrink_semantics(
        self,
        devices: list,
        previous_budgets: Dict[int, Optional[int]],
        new_total_bytes: int,
        tolerance_bytes: int,
    ) -> bool:
        """Return True for both new shrinks and pending same-target shrinks.

        Force-shrink retries often arrive after MemInfo.total_size already
        equals the requested target, while ShmControlBlock.actualSizeBytes is
        still above it because a chunk was held by an in-flight search. Treating
        that as a non-shrink makes the force nudge move upward and briefly
        expands the pool, which is the opposite of the pending shrink intent.
        """
        if self._budget_request_is_shrink(previous_budgets, new_total_bytes):
            return True

        known = [
            int(v) for v in previous_budgets.values() if v is not None
        ]
        target = int(new_total_bytes)
        if not known or not all(target <= prev for prev in known):
            return False

        threshold = target + int(tolerance_bytes)
        for raw_device_id in devices:
            actual, _ = self._read_ctrl_actual_available(int(raw_device_id))
            if int(actual) > threshold:
                return True
        return False

    @staticmethod
    def _keep_pending_budget_target(
        reason: str,
        per_device: Dict[str, Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Report that a timed-out shrink target is intentionally left active."""
        return {
            "status": "not_needed",
            "reason": reason,
            "per_device": per_device,
        }

    def _write_budget_to_devices(self, devices: list, budget_bytes: int) -> Dict[int, str]:
        """Write MemInfo.total_size for all listed devices."""
        import os
        import struct

        write_errors: Dict[int, str] = {}
        for raw_device_id in devices:
            device_id = int(raw_device_id)
            shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
            try:
                if not os.path.exists(shm_path):
                    raise FileNotFoundError(f"SHM not found: {shm_path}")
                with open(shm_path, "r+b") as f:
                    f.seek(0)
                    f.write(struct.pack("=q", int(budget_bytes)))
            except Exception as e:
                logger.error(
                    "[set_budget] GPU %d SHM write failed: %s", device_id, e,
                )
                write_errors[device_id] = str(e)
        return write_errors

    def _read_budget_from_devices(self, devices: list) -> Dict[int, Optional[int]]:
        """Read MemInfo.total_size before a locked budget mutation.

        The values are used only to cancel an in-flight target if convergence
        polling times out. Restoring them while the writer lock is still held
        prevents the C++ pollLoop from applying the timed-out target later while
        normal searches are running again.
        """
        import os
        import struct

        budgets: Dict[int, Optional[int]] = {}
        for raw_device_id in devices:
            device_id = int(raw_device_id)
            shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
            try:
                if not os.path.exists(shm_path):
                    raise FileNotFoundError(f"SHM not found: {shm_path}")
                with open(shm_path, "rb") as f:
                    data = f.read(8)
                if len(data) != 8:
                    raise RuntimeError(f"short read from {shm_path}: {len(data)}")
                budgets[device_id] = int(struct.unpack("=q", data)[0])
            except Exception as exc:
                logger.warning(
                    "[set_budget] GPU %d previous budget read failed: %s",
                    device_id,
                    exc,
                )
                budgets[device_id] = None
        return budgets

    def _write_budget_map_to_devices(
        self,
        budget_by_device: Dict[int, Optional[int]],
    ) -> Dict[int, str]:
        """Write per-device MemInfo.total_size values."""
        import os
        import struct

        write_errors: Dict[int, str] = {}
        for raw_device_id, raw_budget in budget_by_device.items():
            device_id = int(raw_device_id)
            if raw_budget is None:
                write_errors[device_id] = "previous budget unavailable"
                continue
            shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
            try:
                if not os.path.exists(shm_path):
                    raise FileNotFoundError(f"SHM not found: {shm_path}")
                with open(shm_path, "r+b") as f:
                    f.seek(0)
                    f.write(struct.pack("=q", int(raw_budget)))
            except Exception as exc:
                logger.error(
                    "[set_budget] GPU %d rollback SHM write failed: %s",
                    device_id,
                    exc,
                )
                write_errors[device_id] = str(exc)
        return write_errors

    def _budget_writer_timeout_results(
        self,
        devices: list,
        requested_budget: int,
        writer_timeout_ms: int,
    ) -> Dict[str, Dict[str, Any]]:
        """Build per-device failures when no budget write was performed."""
        per_device: Dict[str, Dict[str, Any]] = {}
        for raw_device_id in devices:
            device_id = int(raw_device_id)
            actual, available = self._read_ctrl_actual_available(device_id)
            per_device[str(device_id)] = {
                "status": "FAILED",
                "actual_budget": int(actual),
                "available_bytes": int(available),
                "error": (
                    "maintenance writer lock timeout before set_budget write "
                    f"({writer_timeout_ms}ms, requested={requested_budget})"
                ),
            }
        return per_device

    @staticmethod
    def _budget_results_may_apply_later(
        per_device: Dict[str, Dict[str, Any]]
    ) -> bool:
        """True when a written target may still be pending in C++ pollLoop."""
        for result in per_device.values():
            status = str(result.get("status", "FAILED"))
            error = str(result.get("error", "")).lower()
            if status == "PENDING":
                return True
            if status == "FAILED" and "timeout" in error:
                return True
        return False

    def _rollback_budget_target_locked(
        self,
        devices: list,
        previous_budgets: Dict[int, Optional[int]],
        timeout_ms: int,
        reason: str,
    ) -> Dict[str, Any]:
        """Cancel a timed-out target before releasing the writer lock."""
        rollback_errors = self._write_budget_map_to_devices(previous_budgets)
        rollback_results: Dict[str, Dict[str, Any]] = {}
        for raw_device_id in devices:
            device_id = int(raw_device_id)
            previous = previous_budgets.get(device_id)
            if previous is None or device_id in rollback_errors:
                actual, available = self._read_ctrl_actual_available(device_id)
                rollback_results[str(device_id)] = {
                    "status": "FAILED",
                    "actual_budget": int(actual),
                    "available_bytes": int(available),
                    "error": rollback_errors.get(
                        device_id, "previous budget unavailable"
                    ),
                }
                continue
            rollback_results[str(device_id)] = self._poll_budget_convergence(
                device_id, int(previous), int(timeout_ms)
            )
        return {
            "status": "completed"
            if not self._budget_results_may_apply_later(rollback_results)
            else "partial",
            "reason": reason,
            "per_device": rollback_results,
        }

    @staticmethod
    def _read_ctrl_actual_available(device_id: int) -> tuple:
        """Best-effort read of current pool controller actual/available bytes."""
        try:
            from faiss.gpu_pool_controller import get_pool_controller
            ctrl = get_pool_controller(int(device_id))
            if ctrl is not None:
                snap = ctrl.read_ctrl_block()
                return int(snap.actual_size_bytes), int(snap.available_bytes)
        except Exception:
            pass
        return 0, 0

    def _poll_devices_budget(
        self,
        devices: list,
        requested_budget: int,
        timeout_ms: int,
        write_errors: Dict[int, str],
        accept_shrink_actual: bool = False,
        tolerance_bytes: int = 0,
    ) -> Dict[str, Dict[str, Any]]:
        """Poll all devices and convert write failures into FAILED entries."""
        per_device: Dict[str, Dict[str, Any]] = {}
        for raw_device_id in devices:
            device_id = int(raw_device_id)
            if device_id in write_errors:
                per_device[str(device_id)] = {
                    "status": "FAILED",
                    "actual_budget": 0,
                    "available_bytes": 0,
                    "error": f"SHM write failed: {write_errors[device_id]}",
                }
                continue
            per_device[str(device_id)] = self._poll_budget_convergence(
                device_id,
                int(requested_budget),
                int(timeout_ms),
                accept_shrink_actual=accept_shrink_actual,
                tolerance_bytes=tolerance_bytes,
            )
        return per_device

    def _budget_results_need_force(
        self,
        per_device: Dict[str, Dict[str, Any]],
        target_budget: int,
        tolerance_bytes: int,
    ) -> bool:
        """Return True when any device still owns capacity above target."""
        threshold = int(target_budget) + int(tolerance_bytes)
        for result in per_device.values():
            status = str(result.get("status", "FAILED"))
            try:
                actual = int(result.get("actual_budget", 0))
            except Exception:
                actual = 0
            if actual > threshold:
                return True
            if status in ("FAILED", "PENDING") and actual > 0:
                return True
        return False

    def _poll_budget_convergence(
        self,
        device_id: int,
        requested_budget: int,
        timeout_ms: int,
        accept_shrink_actual: bool = False,
        tolerance_bytes: int = 0,
    ) -> Dict[str, Any]:
        """Poll one device's ShmControlBlock until C++ pollLoop converges."""
        import time

        try:
            from faiss.gpu_pool_controller import get_pool_controller
            ctrl = get_pool_controller(device_id)
        except Exception:
            ctrl = None

        if ctrl is None:
            return {
                "status": "FAILED",
                "actual_budget": 0,
                "available_bytes": 0,
                "error": "no pool controller; capacity effect is unobservable",
            }

        deadline = time.monotonic() + timeout_ms / 1000.0
        poll_count = 0
        last_snap = None
        while time.monotonic() < deadline:
            try:
                snap = ctrl.read_ctrl_block()
                last_snap = snap
                poll_count += 1
                if (
                    accept_shrink_actual
                    and int(snap.actual_size_bytes) > 0
                    and int(snap.actual_size_bytes)
                    <= int(requested_budget) + int(tolerance_bytes)
                ):
                    return {
                        "status": "SUCCESS",
                        "actual_budget": int(snap.actual_size_bytes),
                        "available_bytes": int(snap.available_bytes),
                        "error": (
                            snap.error_msg
                            or "actual budget already satisfies shrink target"
                        ),
                    }
                if (
                    snap.target_size_bytes == requested_budget
                    and snap.is_terminal()
                ):
                    return {
                        "status": snap.status.name,
                        "actual_budget": int(snap.actual_size_bytes),
                        "available_bytes": int(snap.available_bytes),
                        "error": snap.error_msg or "",
                    }
            except Exception as e:
                logger.warning(
                    "[set_budget] GPU %d poll error: %s", device_id, e,
                )
            time.sleep(0.05)

        if last_snap is not None:
            err = (
                f"timeout after {poll_count} polls; "
                f"last: target={last_snap.target_size_bytes}, "
                f"status={last_snap.status.name}, "
                f"actual={last_snap.actual_size_bytes}"
            )
            return {
                "status": "FAILED",
                "actual_budget": int(last_snap.actual_size_bytes),
                "available_bytes": int(last_snap.available_bytes),
                "error": err,
            }
        return {
            "status": "FAILED",
            "actual_budget": 0,
            "available_bytes": 0,
            "error": f"timeout after {poll_count} polls; no snapshot",
        }


    def _get_shards(self) -> list:
        """Get the per-GPU index shards from the engine.

        Recognizes three layouts:
          * ``engine.gpu_shards`` — explicit per-shard list (preferred)
          * ``engine.index`` is an ``IndexShardsIVF`` — enumerate children
          * ``engine.index`` is a single GpuIndex — wrap as 1-element list
        """
        engine = self._engine
        if hasattr(engine, "gpu_shards") and engine.gpu_shards:
            return list(engine.gpu_shards)
        idx = getattr(engine, "index", None)
        if idx is None:
            return []
        # IndexShardsIVF / IndexShards-like multi-GPU wrapper.
        if hasattr(idx, "count") and hasattr(idx, "at"):
            try:
                from ..gpu_wrappers import downcast_index
                shards = []
                for i in range(int(idx.count())):
                    raw = idx.at(i)
                    typed = downcast_index(raw) or raw
                    shards.append(typed)
                if shards:
                    return shards
            except Exception:
                pass
        return [idx]

    def _get_shards_index(self):
        """Return the IndexShardsIVF wrapper (if multi-GPU) for mapping ops.

        Returns ``None`` when running single-GPU; callers must guard.
        """
        engine = self._engine
        idx = getattr(engine, "index", None)
        if idx is None:
            return None
        if hasattr(idx, "count") and hasattr(idx, "at") and hasattr(
            idx, "setListShard"
        ):
            return idx
        return None

    def _update_python_list_owner(self, list_id: int, src_gpu: int, dst_gpu: int) -> None:
        """Keep Python-side routing metadata in sync with C++ migration."""
        engine = self._engine
        lid = int(list_id)
        src = int(src_gpu)
        dst = int(dst_gpu)

        mapping = getattr(engine, "_list_to_shard", None)
        if mapping is not None and len(mapping) > 0:
            if not (0 <= lid < len(mapping)):
                raise RuntimeError(
                    f"engine._list_to_shard missing list {lid} "
                    f"(size={len(mapping)})"
                )
            if not isinstance(mapping, list):
                mapping = list(mapping)
                setattr(engine, "_list_to_shard", mapping)
            mapping[lid] = dst

        per_shard = getattr(engine, "_list_ids_per_shard", None)
        if per_shard is not None and len(per_shard) > max(src, dst):
            try:
                if lid in per_shard[src]:
                    per_shard[src].remove(lid)
                if lid not in per_shard[dst]:
                    per_shard[dst].append(lid)
            except Exception:
                pass

        epoch = int(getattr(engine, "_list_to_shard_epoch", 0) or 0) + 1
        setattr(engine, "_list_to_shard_epoch", epoch)

        adapter = getattr(engine, "_ours_adapter", None)
        if adapter is not None and mapping is not None and len(mapping) > 0:
            try:
                adapter._list_to_shard = list(mapping)
            except Exception:
                pass

    async def _serve(self):
        """Start the asyncio server."""
        os.makedirs(os.path.dirname(self._socket_path), exist_ok=True)
        if os.path.exists(self._socket_path):
            os.unlink(self._socket_path)

        self._server = await asyncio.start_unix_server(
            self._handle_client, path=self._socket_path
        )
        logger.info(
            "FaissSocketServer listening on %s", self._socket_path
        )
        async with self._server:
            await self._server.serve_forever()

    def start(self):
        """Start the socket server in a background thread."""
        import threading

        def _run():
            self._loop = asyncio.new_event_loop()
            asyncio.set_event_loop(self._loop)
            try:
                self._loop.run_until_complete(self._serve())
            except asyncio.CancelledError:
                pass
            finally:
                self._loop.close()

        self._thread = threading.Thread(
            target=_run, daemon=True, name="FaissSocketServer"
        )
        self._thread.start()

    def stop(self):
        """Stop the socket server."""
        if self._server and self._loop:
            self._loop.call_soon_threadsafe(self._server.close)
        if self._thread:
            self._thread.join(timeout=5.0)
            self._thread = None
        # Cleanup socket file
        try:
            if os.path.exists(self._socket_path):
                os.unlink(self._socket_path)
        except OSError:
            pass
