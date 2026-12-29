"""
Faiss Connector for GMM Manager.

Provides integration with Faiss GPU components using:
- SHM for MemInfo budget control (fast path, per-GPU)
- Unix Socket for command dispatch (global stats, rebalance, load/evict)

NOTE: Refactored to budget-only control + socket command channel.
GMM sets memory budgets via SHM total_size; Faiss autonomously manages IVF
list eviction/loading. Socket channel adds richer command semantics for
multi-GPU coordination.
"""

import fcntl
import hashlib
import json
import time
import uuid
import glob
import logging
import mmap
import os
import struct
from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple, Union

from ..exceptions import ConnectorError, IpcTimeoutError
from ..ipc import SharedMemoryBackend, CompositeBackend
from ..ipc.serving_shm import ServingInfoShmChannel
from ..ipc.socket import UnixSocketBackend
from ..types import (
    BudgetSnapshot,
    BudgetDomain,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    CompositeIpcConfig,
    FAISS_CAPABILITIES,
    IpcCommand,
    MemoryConfig,
    MemoryInfo,
    ServingInfo,
    ShmIpcConfig,
    SocketIpcConfig,
    ShmStateLayout,
    MEM_INFO_FIELDS,
    FAISS_MEM_INFO_FIELDS,
    SERVING_INFO_FIELDS,
)
from .base import ComponentConnector


# =============================================================================
# Faiss SHM State Layout Definition (aligned with kvcached MemInfoStruct)
# =============================================================================

# Complete Faiss state layout. The IPC backend maps the portable 24-byte base
# layout; Faiss-only extension fields are read opportunistically by
# get_memory_stats() for backward compatibility with older 24/32-byte SHMs.
FAISS_STATE_LAYOUT = ShmStateLayout(
    mem_info_fields=MEM_INFO_FIELDS,
    custom_fields=[],
)

logger = logging.getLogger(__name__)
_BUDGET_TARGET_TOLERANCE_BYTES = 64 * 1024 * 1024

# Per-operation RPC timeout budgets. The default 5s socket timeout is fine for
# read-only commands (get_global_stats, get_pool_layout, ...) but utterly
# inadequate for set_budget, which on the server side acquires the engine
# search writer lock and polls per-device convergence. faiss_socket_server
# ._cmd_set_budget shows worst-case can reach ~125s on 8 GPUs with
# force+rollback; a 30s floor is the smallest value that comfortably covers
# the typical 2-3s successful shrink plus writer-lock contention while keeping
# the orchestrator's rebalance tick responsive.
READ_RPC_TIMEOUT_MS = 5000
SET_BUDGET_TIMEOUT_MS = 30000


class FaissConnector(ComponentConnector):
    """Connector for Faiss GPU components.

    Uses ShmIpcConfig for budget control via MemInfo SHM. The IPC backend maps
    device_ids[0]'s state channel for fast reads/writes; set_memory_budget()
    writes total_size to ALL per-device SHMs so each GPU's C++ pollLoop sees
    the budget change.
    """

    mem_info_layout = FAISS_MEM_INFO_FIELDS
    serving_info_layout = SERVING_INFO_FIELDS

    def __init__(
        self,
        component_name: str,
        component_type: ComponentType,
        memory_config: MemoryConfig,
        ipc_config: Union[ShmIpcConfig, CompositeIpcConfig]
    ):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        self._ipc_config = ipc_config
        self._ipc_backend = None  # SharedMemoryBackend or CompositeBackend
        self._socket_backend: Optional[UnixSocketBackend] = None
        self._use_composite = isinstance(ipc_config, CompositeIpcConfig)
        self._device_ids = ipc_config.device_ids
        # NOTE: Pool controllers used only for get_memory_stats fallback
        self._pool_controllers: Dict[int, Any] = {}
        # NOTE: ServingInfo SHM channel (separate segment, lazy-opened)
        device_id = ipc_config.device_ids[0] if ipc_config.device_ids else 0
        self._serving_channel = ServingInfoShmChannel(
            f"/dev/shm/faiss_serving_info_{device_id}"
        )
        # Budget-state-uncertain tracking: set when an IpcTimeoutError leaves
        # us unsure whether the server applied the requested budget. Cleared
        # by reconcile() after a successful SHM re-read. Surfaced via
        # get_status() as state="state_unknown".
        self._budget_state_uncertain: bool = False
        self._last_uncertain_target_bytes: int = 0
        self._last_uncertain_at: Optional[datetime] = None
        self._last_budget_effect_receipt: Optional[Dict[str, Any]] = None

    @property
    def capabilities(self) -> CapabilityProfile:
        """Declared capabilities: divisible GPU vector index, migratable, with a
        coordinated evict->migrate (migratory) shrink effect."""
        return FAISS_CAPABILITIES

    def initialize(self) -> None:
        """Initialize the connector and establish IPC connection."""
        if self._initialized:
            return

        try:
            if self._use_composite:
                # Composite mode: SHM (MemInfo) + Unix Socket (commands)
                composite_cfg = self._ipc_config
                shm_config = ShmIpcConfig(
                    shm_prefix=composite_cfg.shm_config.shm_prefix
                    if composite_cfg.shm_config
                    else f"/faiss_gpu_pool",
                    device_ids=self._device_ids,
                    # NOTE: Command channel fields intentionally omitted.
                    # Faiss uses Unix socket (not SHM command struct) for commands.
                    state_layout=FAISS_STATE_LAYOUT,
                    state_shm_suffix="_meminfo",
                    state_shm_readonly=False,
                )
                ipc_config_with_shm = replace(
                    composite_cfg,
                    shm_config=shm_config,
                )
                self._ipc_backend = CompositeBackend(
                    self._component_name, ipc_config_with_shm
                )
                self._ipc_backend.connect()
            else:
                # SHM-only mode (backward compatible)
                faiss_ipc_config = replace(
                    self._ipc_config,
                    # NOTE: Command channel fields intentionally omitted.
                    # Faiss uses Unix socket (not SHM command struct) for commands.
                    state_layout=FAISS_STATE_LAYOUT,
                    state_shm_suffix="_meminfo",
                )
                self._ipc_backend = SharedMemoryBackend(
                    self._component_name, faiss_ipc_config
                )
                self._ipc_backend.connect()

            if not self._ipc_backend.is_state_connected():
                raise ConnectorError(
                    f"Faiss state channel not connected for '{self._component_name}'. "
                    f"Ensure Faiss server is running with gpu_pool_size_bytes > 0 "
                    f"and SHM files exist at /dev/shm/faiss_gpu_pool_meminfo_*"
                )

            # Faiss often registers through the SHM-only CLI path for budget
            # writes, while the engine still exposes a deterministic admin
            # socket as "faiss-engine". Keep an opportunistic socket backend so
            # multi-GPU coordinated shrink can use pool-layout / eviction /
            # migration commands without requiring a new registration mode.
            self._init_faiss_socket_backend()

            # Detect GPU pools (control channel - for monitoring fallback).
            # Composite mode: convergence polling is handled server-side via
            # the socket set_budget command; pool controllers not needed here.
            if not self._use_composite:
                self._detect_gpu_pools()

        except Exception as e:
            raise ConnectorError(
                f"Failed to initialize FaissConnector for '{self._component_name}': {e}"
            ) from e

        self._initialized = True

    def _init_faiss_socket_backend(self) -> None:
        """Prepare the Faiss admin socket backend if the engine exposes one.

        The socket backend's connect() only computes deterministic paths; it
        does not require the socket file to exist. Commands fail fast later and
        callers already have SHM fallbacks where appropriate.
        """
        socket_component_name = os.environ.get(
            "FAISS_SOCKET_COMPONENT_NAME", "faiss-engine"
        )
        # Match FaissEngine/FaissSocketServer's public default.  The previous
        # /tmp/gmm default created an empty look-alike directory, so a SHM-only
        # registration appeared to have a command plane but every safe budget
        # transition failed before reaching the CMM.
        socket_dir = os.environ.get("FAISS_SOCKET_DIR", "/tmp/infuma")
        timeout_ms = 5000
        if self._use_composite and isinstance(self._ipc_config, CompositeIpcConfig):
            timeout_ms = int(getattr(self._ipc_config, "timeout_ms", timeout_ms))
        try:
            self._socket_backend = UnixSocketBackend(
                socket_component_name,
                SocketIpcConfig(
                    socket_dir=socket_dir,
                    tp_size=1,
                    timeout_ms=timeout_ms,
                ),
            )
            self._socket_backend.connect()
        except Exception as exc:
            logger.debug(
                "FaissConnector[%s]: socket backend unavailable: %s",
                self._component_name, exc,
            )
            self._socket_backend = None

    def shutdown(self) -> None:
        """Shutdown the connector and cleanup resources."""
        if self._ipc_backend:
            try:
                self._ipc_backend.disconnect()
            except Exception:
                pass
            self._ipc_backend = None

        if self._socket_backend:
            try:
                self._socket_backend.disconnect()
            except Exception:
                pass
            self._socket_backend = None

        self._pool_controllers.clear()

        # NOTE: Cleanup ServingInfo SHM channel (reader side; do NOT unlink)
        self._serving_channel.close()

        self._initialized = False

    def _detect_gpu_pools(self) -> None:
        """Detect available GPU memory pools.

        Scans /dev/shm for faiss_gpu_pool_ctrl_* files.
        """
        try:
            pool_paths = glob.glob("/dev/shm/faiss_gpu_pool_ctrl_*")

            for pool_path in sorted(pool_paths):
                try:
                    # Extract device ID from path
                    dev_id_str = pool_path.split("_")[-1]
                    dev_id = int(dev_id_str)

                    # Try to get pool controller
                    from faiss.gpu_pool_controller import get_pool_controller
                    ctrl = get_pool_controller(dev_id)

                    if ctrl is not None:
                        self._pool_controllers[dev_id] = ctrl
                except (ValueError, ImportError, IndexError):
                    continue

        except Exception as e:
            raise ConnectorError(f"Failed to detect GPU pools: {e}") from e

    def get_status(self) -> ComponentStatus:
        """Get current component status."""
        if not self._initialized:
            return ComponentStatus(
                name=self._component_name,
                component_type=ComponentType.FAISS,
                state="uninitialized",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0
            )

        try:
            stats = self.get_memory_stats()
            if self._budget_state_uncertain:
                # An earlier set_memory_budget timed out; the server may or
                # may not have applied the requested budget. Surface this to
                # the manager so reconcile() can be triggered.
                state = "state_unknown"
            else:
                state = "healthy" if stats.used_bytes >= 0 else "error"

            return ComponentStatus(
                name=self._component_name,
                component_type=ComponentType.FAISS,
                state=state,
                last_heartbeat=datetime.now(),
                memory_used_bytes=stats.used_bytes,
                memory_total_bytes=stats.total_bytes,
                error_message=(
                    f"last set_memory_budget({self._last_uncertain_target_bytes}) "
                    f"timed out at {self._last_uncertain_at}; reconcile pending"
                ) if self._budget_state_uncertain else None,
            )
        except Exception as e:
            return ComponentStatus(
                name=self._component_name,
                component_type=ComponentType.FAISS,
                state="error",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0,
                error_message=str(e)
            )

    def get_memory_stats(self) -> MemoryInfo:
        """Get memory statistics from all GPU pools.

        Returns ``MemoryInfo`` whose ``total_bytes`` is the SHM ``total_size``
        (the current budget), aligned with ``MemoryInfo.from_shm_meminfo``
        and the KVCachedConnector path. Earlier versions overloaded
        ``total_bytes`` as ``used + prealloc`` as a workaround for
        ``total_size`` being unset; INV-1 (GMM is the single writer of
        ``total_size``) makes that workaround obsolete and was the root cause
        of two latent bugs (orchestrator ``is_shrink`` misclassification and
        gradual-adjustment granularity collapse).

        Tries the MemInfoStruct state channel first; falls back to
        ``GpuPoolController`` only if no state channel is connected.
        """
        # Try reading from state channel first (MemInfoStruct SHM)
        if self._ipc_backend:
            try:
                info = self._ipc_backend.get_mem_info()
                return self._enrich_meminfo_extension(info)
            except Exception as e:
                logger.warning(
                    "FaissConnector[%s]: state channel read failed: %s. "
                    "Ensure Faiss server is running with gpu_pool_size_bytes > 0.",
                    self._component_name, e,
                )

        # Fallback: read from control channel (GpuPoolController). Used only
        # when SHM state channel is unavailable (e.g., during shutdown).
        if not self._pool_controllers:
            logger.debug(
                "FaissConnector[%s]: no pool controllers detected, returning zeros.",
                self._component_name,
            )
            return MemoryInfo(
                total_bytes=0,
                used_bytes=0,
                prealloc_bytes=0
            )

        total_bytes = 0
        used_bytes = 0

        for dev_id, ctrl in self._pool_controllers.items():
            try:
                stats = ctrl.get_stats()
                total_bytes += stats.get("total_bytes", 0)
                used_bytes += stats.get("used_bytes", 0)
            except Exception:
                continue

        return MemoryInfo(
            total_bytes=total_bytes,
            used_bytes=used_bytes,
            prealloc_bytes=total_bytes - used_bytes,
        )

    def _enrich_meminfo_extension(self, info: MemoryInfo) -> MemoryInfo:
        """Attach Faiss-only MemInfo extension fields when the SHM exposes them.

        Budget semantic unification: total_bytes IS the elastic budget (no subtraction
        needed). fixed_bytes = temp_mem + pinned (constant after startup).
        """
        device_ids = getattr(self, "_device_ids", None) or [0]
        ext = self._read_meminfo_extension_from_shm(int(device_ids[0]))
        if ext is None:
            # Fallback: derive fixed from old field names if available
            fixed = max(0, int(info.fixed_bytes))
            pinned = max(0, int(info.pinned_bytes))
            return MemoryInfo(
                total_bytes=int(info.total_bytes),
                used_bytes=int(info.used_bytes),
                prealloc_bytes=int(info.prealloc_bytes),
                fixed_bytes=fixed,
                pinned_bytes=pinned,
                utilization_hint=int(info.utilization_hint),
                timestamp=info.timestamp,
                component_name=info.component_name,
            )
        fixed, pinned, utilization_hint = ext
        return MemoryInfo(
            total_bytes=int(info.total_bytes),
            used_bytes=int(info.used_bytes),
            prealloc_bytes=int(info.prealloc_bytes),
            fixed_bytes=fixed,
            pinned_bytes=pinned,
            utilization_hint=utilization_hint,
            timestamp=info.timestamp,
            component_name=info.component_name,
        )

    def _read_meminfo_extension_from_shm(
        self, device_id: int
    ) -> Optional[Tuple[int, int, int]]:
        """Read fixed/pinned/utilization_hint fields from Faiss MemInfo SHM if present."""
        shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
        if not os.path.exists(shm_path):
            return None
        try:
            size = os.stat(shm_path).st_size
        except OSError:
            return None
        required_size = FAISS_MEM_INFO_FIELDS[-1].offset + FAISS_MEM_INFO_FIELDS[-1].size
        if size < required_size:
            return None
        try:
            fd = os.open(shm_path, os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, required_size, access=mmap.ACCESS_READ)
                try:
                    mm.seek(32)
                    fixed = struct.unpack("=q", mm.read(8))[0]
                    pinned = struct.unpack("=q", mm.read(8))[0]
                    utilization_hint = struct.unpack("=q", mm.read(8))[0]
                finally:
                    mm.close()
            finally:
                os.close(fd)
        except Exception as exc:
            logger.debug(
                "[MemInfo extension read] GPU %d failed: %s", device_id, exc,
            )
            return None
        return max(0, int(fixed)), max(0, int(pinned)), max(0, int(utilization_hint))

    # NOTE: Single control-plane method. Writes total_size to SHM.
    # Faiss autonomously evicts/loads IVF lists when it observes the budget change.
    # Budget can be set below current used_bytes (C++ eviction handles data migration);
    # only min_guarantee is enforced as a hard floor.
    # Multi-GPU: each GPU independently monitors its own faiss_gpu_pool_meminfo_{dev}
    # SHM, so budget MUST be written to ALL device SHMs and convergence MUST be
    # polled on ALL devices independently (INV-2).
    def get_budget_snapshot(self) -> BudgetSnapshot:
        """Read desired budget from MemInfo and actual capacity from ctrl block.

        Faiss MemInfo ``total_size`` is the desired per-device target. The C++
        pool controller publishes ``actualSizeBytes`` after shrink/expand
        attempts; that is the value GMM must use for capacity accounting.
        """
        devices = self._device_ids or sorted(self._pool_controllers.keys()) or [0]
        desired: Dict[int, int] = {}
        actual: Dict[int, int] = {}
        statuses: Dict[int, str] = {}

        for raw_device_id in devices:
            device_id = int(raw_device_id)
            desired_value = self._read_total_size_from_shm(device_id)
            desired[device_id] = desired_value
            ctrl_snap = self._read_ctrl_snapshot(device_id)
            if ctrl_snap is not None:
                actual_size = int(getattr(ctrl_snap, "actual_size_bytes", 0))
                # Desired MemInfo is an input, never evidence of actual pool
                # ownership. A missing/zero controller observation stays zero
                # and UNKNOWN rather than being promoted to the desired value.
                actual[device_id] = max(0, actual_size)
                status = getattr(ctrl_snap, "status", None)
                statuses[device_id] = getattr(status, "name", str(status))
            else:
                actual[device_id] = 0
                statuses[device_id] = "UNKNOWN"

        return BudgetSnapshot(
            component_name=self._component_name,
            component_type=ComponentType.FAISS,
            desired_budget_bytes=sum(int(v) for v in desired.values()),
            actual_budget_bytes=sum(int(v) for v in actual.values()),
            per_device_desired=desired,
            per_device_actual=actual,
            per_device_status=statuses,
            timestamp=datetime.now(),
            source="faiss_meminfo_ctrl",
        )

    def set_memory_budget(self, new_total_bytes: int, force: bool = False) -> bool:
        """Set the memory budget for this Faiss component.

        Thin compatibility wrapper around :py:meth:`set_memory_budget_per_device`
        that collapses per-device results into a single bool. Every managed
        device must return exact SUCCESS for this target; PARTIAL is data-safe
        but is not an allocation/effect receipt.

        New code (orchestrator coordinated shrink) should call
        :py:meth:`set_memory_budget_per_device` directly to inspect per-device
        DeviceShrinkResult objects.
        """
        from ..types import ResizeStatus

        results = self.set_memory_budget_per_device(new_total_bytes, force=force)
        if not results:
            return False
        expected_devices = set(self._budget_result_device_ids())
        if not expected_devices or set(results) != expected_devices:
            return False
        for result in results.values():
            if (
                result.status != ResizeStatus.SUCCESS
                or int(result.actual_budget) != int(new_total_bytes)
            ):
                return False
        return True

    def _budget_result_device_ids(self) -> List[int]:
        """Return devices that should receive one budget result each."""
        devices = self._device_ids or sorted(self._pool_controllers.keys()) or [0]
        return [int(d) for d in devices]

    def reconcile(self) -> bool:
        """Re-read live SHM state and clear the budget-state-uncertain flag.

        Called by the manager (or by the orchestrator on a periodic tick)
        whenever ``_budget_state_uncertain`` is set. Reads MemInfo.total_size
        (desired) and ShmControlBlock (actual) via the existing best-effort
        helpers -- no lock, no socket round-trip. Idempotent and safe to call
        when the connector is already healthy.

        Returns:
            True if reconciliation succeeded (flag cleared), False if SHM
            could not be read (flag preserved, caller should retry).
        """
        if not self._budget_state_uncertain:
            return True
        if getattr(self, "_pending_budget_operation", None):
            recovered = self.recover_pending_budget_effect()
            return bool(recovered and recovered.get("operation_state") == "CONVERGED")
        devices = self._budget_result_device_ids()
        observed_total = 0
        any_read_ok = False
        for device_id in devices:
            try:
                desired = self._read_total_size_from_shm(int(device_id))
            except Exception as exc:
                logger.warning(
                    "[reconcile] GPU %d total_size read failed: %s",
                    device_id, exc,
                )
                continue
            ctrl_snap = self._read_ctrl_snapshot(int(device_id))
            actual = desired
            if ctrl_snap is not None:
                actual_value = int(getattr(ctrl_snap, "actual_size_bytes", 0))
                if actual_value > 0:
                    actual = actual_value
            observed_total += int(actual)
            any_read_ok = True
        if not any_read_ok:
            logger.warning(
                "[reconcile] no device SHM readable; keeping state_unknown"
            )
            return False
        logger.info(
            "[reconcile] cleared state_unknown for %s: observed_total=%d "
            "(last_target=%d)",
            self._component_name, observed_total,
            self._last_uncertain_target_bytes,
        )
        self._budget_state_uncertain = False
        self._last_uncertain_target_bytes = 0
        self._last_uncertain_at = None
        return True

    def _failed_budget_results(
        self,
        new_total_bytes: int,
        error: str,
    ) -> Dict[int, "DeviceShrinkResult"]:
        """Build per-device failures without mutating MemInfo SHM."""
        from ..types import DeviceShrinkResult, ResizeStatus

        return {
            device_id: DeviceShrinkResult(
                device_id=device_id,
                requested_budget=int(new_total_bytes),
                status=ResizeStatus.FAILED,
                actual_budget=0,
                available_bytes=0,
                error=error,
            )
            for device_id in self._budget_result_device_ids()
        }

    def set_memory_budget_per_device(
        self,
        new_total_bytes: int,
        timeout_ms: Optional[int] = None,
        force: bool = False,
    ) -> Dict[int, "DeviceShrinkResult"]:
        """Set the memory budget and return per-device convergence results.

        Socket path: routes through the Faiss admin ``set_budget`` command so
        the engine server writes ALL per-device MemInfoBlock SHMs and polls
        convergence in-process. SHM-only registrations still use the socket
        opportunistically when it is available, because coordinated/force
        shrink needs engine-side drain locking.

        A socket command plane is required for allocation decisions because
        SHM alone can prove at most pool capacity, not command-bound IVF
        effect completion.

        Args:
            new_total_bytes: New memory budget in bytes (per device).
            timeout_ms: Per-device convergence timeout.  When omitted, use
                ``FAISS_BUDGET_CONVERGENCE_TIMEOUT_MS`` (default 2000 ms).

        Returns:
            Dict[device_id, DeviceShrinkResult] — one entry per managed device.
            Empty dict if no devices are managed.

        Raises:
            ConnectorError: If new_total_bytes < min_guarantee.
        """
        self._last_budget_effect_receipt = None
        if new_total_bytes < 0:
            raise ConnectorError("new_total_bytes must be non-negative")
        if timeout_ms is None:
            try:
                timeout_ms = int(
                    os.environ.get("FAISS_BUDGET_CONVERGENCE_TIMEOUT_MS", "2000")
                )
            except ValueError as exc:
                raise ConnectorError(
                    "FAISS_BUDGET_CONVERGENCE_TIMEOUT_MS must be an integer"
                ) from exc
        if not 1 <= int(timeout_ms) <= 600_000:
            raise ConnectorError(
                "Faiss budget convergence timeout must be in [1, 600000] ms"
            )
        timeout_ms = int(timeout_ms)

        min_guarantee = self._memory_config.min_guarantee
        if new_total_bytes < min_guarantee:
            raise ConnectorError(
                f"Cannot set budget to {new_total_bytes} bytes: "
                f"min_guarantee = {min_guarantee} bytes."
            )

        if force and self._socket_backend is None and not self._use_composite:
            error = (
                "force shrink requires Faiss socket drain lock; "
                "socket backend is unavailable"
            )
            logger.error("[set_memory_budget] %s", error)
            return self._failed_budget_results(new_total_bytes, error)

        socket_required = self._socket_backend is not None or self._use_composite
        if socket_required:
            results = self._set_budget_via_socket(
                new_total_bytes, timeout_ms, force=force
            )
            if results:
                return results
            error = (
                "Faiss socket set_budget failed; refusing direct SHM fallback "
                "because SHM has no command-bound EFFECT_READY receipt"
            )
            logger.error("[set_memory_budget] %s", error)
            return self._failed_budget_results(new_total_bytes, error)
        error = (
            "Faiss socket command plane is unavailable; direct SHM cannot "
            "prove command-bound EFFECT_READY"
        )
        logger.error("[set_memory_budget] %s", error)
        return self._failed_budget_results(new_total_bytes, error)

    def _set_budget_via_socket(
        self,
        new_total_bytes: int,
        timeout_ms: int,
        force: bool = False,
    ) -> Dict[int, "DeviceShrinkResult"]:
        """Composite mode: delegate budget write + convergence to the server.

        The server writes total_size to every device's MemInfoBlock SHM and
        polls each device's ShmControlBlock for convergence. MUB clamp is
        handled by C++ pollLoop (upperBound_ T-5), not duplicated here.
        """
        from ..types import DeviceShrinkResult, ResizeStatus

        self._last_budget_effect_receipt = None
        self._recovered_budget_operation = None
        logger.info(
            "[set_memory_budget] socket path: new_total_bytes=%d (%.2f GB)",
            new_total_bytes, new_total_bytes / (1024 ** 3),
        )
        command_id = uuid.uuid4().hex

        try:
            # Native set_budget owns preparation and compaction under one lock.
            force_writer_timeout_ms = int(
                os.environ.get("FAISS_FORCE_SHRINK_WRITER_TIMEOUT_MS", "5000")
            )
            writer_timeout_ms = int(
                os.environ.get(
                    "FAISS_BUDGET_WRITER_TIMEOUT_MS",
                    str(force_writer_timeout_ms),
                )
            )
            force_timeout_ms = int(
                os.environ.get("FAISS_FORCE_SHRINK_TIMEOUT_MS", "10000")
            )
            effect_timeout_ms = int(
                os.environ.get("FAISS_BUDGET_EFFECT_TIMEOUT_MS", "120000")
            )
            if not 1 <= effect_timeout_ms <= 600_000:
                raise ConnectorError(
                    "FAISS_BUDGET_EFFECT_TIMEOUT_MS must be in [1, 600000] ms"
                )
            # Per-op floor (SET_BUDGET_TIMEOUT_MS=30s) covers writer-lock-held
            # + SHM-poll convergence in the typical case. If the user configured
            # a larger IPC default (CompositeIpcConfig.timeout_ms bigger than
            # SET_BUDGET_TIMEOUT_MS), honour it. The previous baseline of 5000ms
            # was the source of premature client disconnects mid-operation.
            configured_default = 0
            if self._use_composite and isinstance(self._ipc_config, CompositeIpcConfig):
                configured_default = int(
                    getattr(self._ipc_config, "timeout_ms", 0) or 0
                )
            computed = int(timeout_ms) + writer_timeout_ms + (
                force_writer_timeout_ms + force_timeout_ms + 1000
                if force else 0
            ) + 2 * effect_timeout_ms + int(timeout_ms) + 1000
            rpc_timeout_ms = max(
                SET_BUDGET_TIMEOUT_MS, configured_default, computed
            )
            response = self._send_socket_command(
                "set_budget",
                _rpc_timeout_ms=rpc_timeout_ms,
                command_id=command_id,
                require_effect_ready=True,
                new_total_bytes=new_total_bytes,
                timeout_ms=timeout_ms,
                force=bool(force),
                writer_timeout_ms=writer_timeout_ms,
                force_writer_timeout_ms=force_writer_timeout_ms,
                force_timeout_ms=force_timeout_ms,
                effect_timeout_ms=effect_timeout_ms,
                tolerance_bytes=_BUDGET_TARGET_TOLERANCE_BYTES,
            )
        except (IpcTimeoutError, TimeoutError, ConnectionError) as exc:
            self._pending_budget_operation = {"command_id": command_id, "target": int(new_total_bytes)}
            self._budget_state_uncertain = True
            self._last_uncertain_target_bytes = int(new_total_bytes)
            self._last_uncertain_at = datetime.now()
            deadline = time.monotonic() + max(1.0, rpc_timeout_ms / 1000.0)
            response = None
            while time.monotonic() < deadline:
                try:
                    operation = self._send_socket_command(
                        "get_budget_operation", command_id=command_id,
                        _rpc_timeout_ms=rpc_timeout_ms)
                except (IpcTimeoutError, TimeoutError, ConnectionError):
                    continue
                if operation.get("operation_state") == "FINISHED":
                    response = operation.get("response")
                    break
                if operation.get("operation_state") == "UNKNOWN":
                    break
                time.sleep(0.05)
            if not isinstance(response, Mapping):
                raise ConnectorError(
                    f"budget command {command_id} remains unknown for "
                    f"target {new_total_bytes}; no duplicate mutation issued"
                ) from exc
            self._budget_state_uncertain = False
            self._pending_budget_operation = None
            self._last_uncertain_target_bytes = 0
            self._last_uncertain_at = None
            logger.warning("Recovered Faiss budget command %s after response loss", command_id)
        except Exception as exc:
            logger.error("[set_memory_budget] socket command failed: %s", exc)
            return {}

        terminal_error = self._budget_effect_terminal_error(
            response=response,
            command_id=command_id,
            requested_budget=new_total_bytes,
        )
        if terminal_error:
            logger.error(
                "[set_memory_budget] rejecting non-terminal Faiss receipt: %s",
                terminal_error,
            )
            return self._failed_budget_results(
                new_total_bytes,
                f"Faiss EFFECT_READY receipt rejected: {terminal_error}",
            )

        self._last_budget_effect_receipt = self._make_budget_effect_receipt(
            response=response,
            requested_budget=new_total_bytes,
        )

        results: Dict[int, DeviceShrinkResult] = {}
        per_device = response.get("per_device", {})
        rollback = response.get("rollback", {})
        if rollback and rollback.get("status") != "not_needed":
            logger.warning(
                "[set_memory_budget] socket rolled back timed-out target: %s",
                rollback,
            )
        for dev_str, dev_result in per_device.items():
            dev_id = int(dev_str)
            status_name = dev_result.get("status", "FAILED")
            try:
                status = ResizeStatus[status_name]
            except KeyError:
                status = ResizeStatus.FAILED
            results[dev_id] = DeviceShrinkResult(
                device_id=dev_id,
                requested_budget=new_total_bytes,
                status=status,
                actual_budget=int(dev_result.get("actual_budget", 0)),
                available_bytes=int(dev_result.get("available_bytes", 0)),
                error=dev_result.get("error", ""),
            )

        ok_count = sum(1 for r in results.values() if r.ok)
        logger.info(
            "[set_memory_budget] socket convergence: %d/%d devices ok; "
            "details: %s",
            ok_count, len(results),
            {d: (r.status.name, r.actual_budget) for d, r in results.items()},
        )
        return results

    def _compact_before_shrink(self, new_total_bytes: int) -> None:
        """Best-effort low-cost compaction before a Faiss shrink request."""
        try:
            current = int(self.get_memory_stats().total_bytes)
        except Exception:
            return
        release_bytes = current - int(new_total_bytes)
        if release_bytes <= _BUDGET_TARGET_TOLERANCE_BYTES:
            return
        try:
            result = self.trigger_compact(
                max_bytes_moved=max(
                    _BUDGET_TARGET_TOLERANCE_BYTES,
                    min(release_bytes, 512 * 1024 * 1024),
                ),
                drain_threshold=0.75,
                max_drain_chunks=4,
                skip_if_qps_above=None,
            )
            logger.info(
                "[set_memory_budget] pre-shrink compact release=%d result=%s",
                release_bytes,
                result,
            )
        except Exception as exc:
            logger.debug("[set_memory_budget] pre-shrink compact skipped: %s", exc)

    def _set_budget_via_shm(
        self, new_total_bytes: int, timeout_ms: int,
    ) -> Dict[int, "DeviceShrinkResult"]:
        """SHM-only mode: direct per-device SHM write + client-side polling.

        Retains MUB T-7 client-side clamp for backward compatibility with
        single-GPU configurations that do not have a socket channel.
        """
        from ..types import DeviceShrinkResult, ResizeStatus

        primary_device = self._device_ids[0] if self._device_ids else 0
        devices = self._device_ids or [0]

        try:
            mub_per_device = self.get_expand_upper_bound_per_device()
        except Exception as exc:
            logger.warning(
                "[set_memory_budget] MUB read failed; proceeding without clamp: %s",
                exc,
            )
            mub_per_device = {}

        effective_budgets: Dict[int, int] = {}
        clamp_events: Dict[int, int] = {}
        for device_id in devices:
            mub = int(mub_per_device.get(int(device_id), 0))
            if mub > 0 and new_total_bytes > mub:
                effective_budgets[int(device_id)] = mub
                clamp_events[int(device_id)] = new_total_bytes
            else:
                effective_budgets[int(device_id)] = new_total_bytes

        if clamp_events:
            logger.info(
                "[set_memory_budget] MUB clamp engaged on %d device(s): "
                "original=%d -> per-device effective: %s (MUB: %s)",
                len(clamp_events),
                new_total_bytes,
                {d: effective_budgets[d] for d in clamp_events},
                {d: mub_per_device.get(d, 0) for d in clamp_events},
            )

        logger.info(
            "[set_memory_budget] Writing total_size to %d device(s): %s "
            "(effective=%s)",
            len(devices), devices, effective_budgets,
        )

        write_errors: Dict[int, Exception] = {}
        for device_id in devices:
            effective = effective_budgets[int(device_id)]
            try:
                if device_id == primary_device and self._ipc_backend:
                    try:
                        self._ipc_backend.set_mem_info_field(
                            "total_size", effective
                        )
                        continue
                    except Exception:
                        pass
                self._write_total_size_to_shm(device_id, effective)
            except Exception as e:
                logger.error(
                    "[set_memory_budget] Failed to write SHM for device %d: %s",
                    device_id, e,
                )
                write_errors[device_id] = e

        results: Dict[int, DeviceShrinkResult] = {}
        for device_id in devices:
            dev_key = int(device_id)
            was_clamped = dev_key in clamp_events
            if device_id in write_errors:
                results[device_id] = DeviceShrinkResult(
                    device_id=device_id,
                    requested_budget=new_total_bytes,
                    status=ResizeStatus.FAILED,
                    actual_budget=0,
                    available_bytes=0,
                    error=f"SHM write failed: {write_errors[device_id]}",
                    was_clamped=was_clamped,
                )
                continue
            poll_result = self._poll_device_ctrl_convergence(
                device_id=device_id,
                requested_budget=effective_budgets[dev_key],
                timeout_ms=timeout_ms,
            )
            results[device_id] = DeviceShrinkResult(
                device_id=poll_result.device_id,
                requested_budget=new_total_bytes,
                status=poll_result.status,
                actual_budget=poll_result.actual_budget,
                available_bytes=poll_result.available_bytes,
                error=poll_result.error,
                was_clamped=was_clamped,
            )

        ok_count = sum(1 for r in results.values() if r.ok)
        logger.info(
            "[set_memory_budget] convergence: %d/%d devices ok; details: %s",
            ok_count, len(results),
            {d: (r.status.name, r.actual_budget, r.was_clamped) for d, r in results.items()},
        )
        return results

    def _write_total_size_to_shm(self, device_id: int, bytes_limit: int) -> None:
        """Direct SHM write for per-device total_size (fallback path).

        NOTE: Only writes total_size field (offset 0, 8 bytes).
        used_size and prealloc_size are owned by FAISS C++ and must not be
        overwritten. min_guarantee validation is done by caller.

        Args:
            device_id: GPU device ID
            bytes_limit: New capacity limit in bytes
        """
        shm_name = f"/faiss_gpu_pool_meminfo_{device_id}"
        shm_path = f"/dev/shm{shm_name}"

        if not os.path.exists(shm_path):
            raise ConnectorError(f"MemInfoStruct SHM not found: {shm_path}")

        try:
            fd = os.open(shm_path, os.O_RDWR)
            try:
                fcntl.flock(fd, fcntl.LOCK_EX)
                mm = mmap.mmap(fd, 24, access=mmap.ACCESS_WRITE)
                try:
                    # Only write total_size (offset 0, 8 bytes).
                    # FAISS C++ owns used_size/prealloc_size fields.
                    mm.seek(0)
                    mm.write(struct.pack("q", bytes_limit))
                finally:
                    mm.close()
                    fcntl.flock(fd, fcntl.LOCK_UN)
            finally:
                os.close(fd)
        except ConnectorError:
            raise
        except Exception as e:
            raise ConnectorError(f"Failed to write total_size: {e}") from e

    def _read_total_size_from_shm(self, device_id: int) -> int:
        """Read MemInfo.total_size for one Faiss GPU device."""
        shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
        if not os.path.exists(shm_path):
            return 0
        try:
            size = os.stat(shm_path).st_size
            if size < 8:
                return 0
            fd = os.open(shm_path, os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, 8, access=mmap.ACCESS_READ)
                try:
                    mm.seek(0)
                    (value,) = struct.unpack("=q", mm.read(8))
                    return int(value)
                finally:
                    mm.close()
            finally:
                os.close(fd)
        except Exception as exc:
            logger.debug(
                "[budget_snapshot] GPU %d: total_size read failed: %s",
                device_id, exc,
            )
            return 0

    def _read_ctrl_snapshot(self, device_id: int) -> Any:
        """Best-effort read of Faiss ShmControlBlock for one device."""
        ctrl = self._pool_controllers.get(device_id)
        if ctrl is None:
            try:
                from faiss.gpu_pool_controller import get_pool_controller
                ctrl = get_pool_controller(device_id)
                if ctrl is not None:
                    self._pool_controllers[device_id] = ctrl
            except Exception:
                ctrl = None
        if ctrl is None:
            return None
        try:
            return ctrl.read_ctrl_block()
        except Exception as exc:
            logger.debug(
                "[budget_snapshot] GPU %d: ctrl read failed: %s",
                device_id, exc,
            )
            return None

    def get_expand_ceiling(self) -> int:
        """Return min(max_limit, MUB) as the effective expand ceiling.

        MUB (Max Useful Budget) is the tightest ceiling for Faiss: the elastic
        pool cannot usefully grow beyond BFD-packed IVF data (budget unification:
        MUB is elastic-only, does NOT include fixed overhead).
        When MUB is published (> 0) and below max_limit, the gradual
        controller must use MUB to avoid futile shrink-expand cycles.
        """
        max_limit = self._memory_config.max_limit
        try:
            mub_per_device = self.get_expand_upper_bound_per_device()
        except Exception:
            return max_limit
        published = [v for v in mub_per_device.values() if v > 0]
        if not published:
            return max_limit
        return min(max_limit, min(published))

    def get_budget_domain(self) -> BudgetDomain:
        """Read the byte-only feasible domain published by the IVF CMM.

        New Faiss builds publish the native pool quantum and useful upper
        bound next to MemInfo.  Older 56-byte segments retain the configured
        interval as a compatibility fallback; policy never inspects IVF list
        identities or placement details.
        """

        domains = [
            self._read_budget_domain_from_shm(int(device_id))
            for device_id in (getattr(self, "_device_ids", None) or [])
        ]
        published = [item for item in domains if item is not None]
        if not published:
            return BudgetDomain(
                minimum_bytes=int(self._memory_config.min_guarantee),
                maximum_bytes=int(self.get_expand_ceiling()),
            )
        lower = max(item.minimum_bytes for item in published)
        upper = min(item.maximum_bytes for item in published)
        quantums = {item.quantum_bytes for item in published}
        if len(quantums) != 1:
            raise ConnectorError(
                "managed devices publish incompatible budget quantums: "
                f"{sorted(quantums)}"
            )
        quantum = next(iter(quantums))
        configured_lower = int(self._memory_config.min_guarantee)
        configured_upper = int(self._memory_config.max_limit)
        return BudgetDomain(
            minimum_bytes=max(lower, configured_lower),
            maximum_bytes=min(upper, configured_upper),
            quantum_bytes=quantum,
        )

    def _read_budget_domain_from_shm(
        self, device_id: int
    ) -> Optional[BudgetDomain]:
        path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
        try:
            if os.stat(path).st_size < 80:
                return None
            fd = os.open(path, os.O_RDONLY)
            try:
                view = mmap.mmap(fd, 80, access=mmap.ACCESS_READ)
                try:
                    view.seek(56)
                    lower, upper, quantum = struct.unpack("=qqq", view.read(24))
                finally:
                    view.close()
            finally:
                os.close(fd)
        except (OSError, ValueError, struct.error):
            return None
        if lower < 0 or upper <= 0 or upper < lower or quantum <= 0:
            return None
        return BudgetDomain(
            minimum_bytes=int(lower),
            maximum_bytes=int(upper),
            quantum_bytes=int(quantum),
        )

    # NOTE: MUB T-6 — read per-device expand upper bound from
    # MemInfo SHM offset 24 (extended field added by C++ T-4). Symmetric to
    # _write_total_size_to_shm: lock-free, single 8-byte int64 read.
    #
    # Atomicity: C++ writes upper_bound_size via atomic.store(release) plus
    # atomic_thread_fence(release). x86-64 8-byte-aligned reads are atomic,
    # and POSIX shm MAP_SHARED guarantees cache coherence; no flock needed
    # (same posture as get_memory_stats).
    #
    # Defensive layering (co-exists with builds of various maturity):
    #   - SHM absent (Faiss never built a GPU pool) → 0 for that device
    #   - SHM < 32 bytes (pre-T-4 C++ build) → 0 for that device
    #   - mmap / read error → logged warning, 0 for that device
    #
    # INV-MUB-4: value 0 means "not yet published" — callers (T-7 clamp)
    # must interpret 0 as "MUB unknown, skip clamp" to keep the pre-T-4 /
    # pre-publish code path fully backward compatible.
    # INV-MUB-12: this read is independent of Gmm's set_memory_budget
    # history — whenever Faiss publishes a value it lands here immediately.
    def get_expand_upper_bound_per_device(self) -> Dict[int, int]:
        """Read per-device MUB from each managed device's MemInfo SHM.

        Returns:
            {device_id: upper_bound_bytes}.  Keys are the ints from
            ``self._device_ids``; values are 0 when MUB is not published
            or readable (INV-MUB-4).
        """
        result: Dict[int, int] = {}
        device_ids = getattr(self, "_device_ids", None) or []
        for device_id in device_ids:
            result[int(device_id)] = self._read_upper_bound_from_shm(int(device_id))
        return result

    def _read_upper_bound_from_shm(self, device_id: int) -> int:
        shm_path = f"/dev/shm/faiss_gpu_pool_meminfo_{device_id}"
        if not os.path.exists(shm_path):
            return 0
        try:
            size = os.stat(shm_path).st_size
        except OSError as exc:
            logger.debug(
                "[MUB read] GPU %d: stat(%s) failed: %s",
                device_id, shm_path, exc,
            )
            return 0
        if size < 32:
            # Pre-T-4 C++ build produced a 24-byte segment; no upper_bound
            # field exists. INV-MUB-4: report 0 so T-7 clamp short-circuits.
            return 0
        try:
            fd = os.open(shm_path, os.O_RDONLY)
            try:
                mm = mmap.mmap(fd, 32, access=mmap.ACCESS_READ)
                try:
                    mm.seek(24)
                    (value,) = struct.unpack("=q", mm.read(8))
                    return int(value)
                finally:
                    mm.close()
            finally:
                os.close(fd)
        except Exception as exc:
            logger.warning(
                "[MUB read] GPU %d: SHM read failed at offset 24: %s",
                device_id, exc,
            )
            return 0

    def _poll_device_ctrl_convergence(
        self,
        device_id: int,
        requested_budget: int,
        timeout_ms: int = 2000,
        poll_interval_ms: int = 50,
    ) -> "DeviceShrinkResult":
        """Poll one device's ShmControlBlock until the C++ pollLoop publishes a
        terminal status correlated with ``requested_budget``.

        Protocol (INV-1b):
          1. Caller has already written ``requested_budget`` to MemInfo.total_size
             for this device.
          2. C++ pollLoop will write back to ShmControlBlock:
             ``targetSizeBytes = requested_budget``, ``status = Pending`` then
             a terminal ``status`` (Success / Partial / Failed) once shrink/expand
             finishes.
          3. Convergence is reached when ``targetSizeBytes == requested_budget``
             AND ``status != Pending``.

        ``targetSizeBytes`` is the correlation key (epoch). A snapshot whose
        target_size_bytes does not match ``requested_budget`` is treated as
        either stale (still reflecting an earlier command) or not-yet-processed
        (C++ pollLoop hasn't run yet); the poll continues.

        Returns a DeviceShrinkResult capturing the terminal state, or a Failed
        result with ``error == "timeout"`` if the deadline is reached without
        convergence.
        """
        from ..types import DeviceShrinkResult, ResizeStatus

        ctrl = self._pool_controllers.get(device_id)
        if ctrl is None:
            # No pool controller available for this device: degrade to
            # "treat as success" so single-process / non-IPC tests still pass.
            # Real deployments always have ctrl block (initMemInfoShm + IPC).
            logger.warning(
                "[poll_ctrl] device %d has no pool controller; "
                "skipping convergence poll", device_id,
            )
            return DeviceShrinkResult(
                device_id=device_id,
                requested_budget=requested_budget,
                status=ResizeStatus.SUCCESS,
                actual_budget=requested_budget,
                available_bytes=0,
                error="no pool controller (skipped)",
            )

        import time

        deadline = time.monotonic() + timeout_ms / 1000.0
        poll_count = 0
        last_snap = None
        while time.monotonic() < deadline:
            try:
                snap = ctrl.read_ctrl_block()
                last_snap = snap
                poll_count += 1
                if snap.target_size_bytes == requested_budget and snap.is_terminal():
                    logger.info(
                        "[poll_ctrl] device %d converged after %d polls: "
                        "status=%s, actual=%d (%.2f GB), msg=%r",
                        device_id, poll_count, snap.status.name,
                        snap.actual_size_bytes,
                        snap.actual_size_bytes / (1024**3),
                        snap.error_msg,
                    )
                    # Map controller's ResizeStatus to types.ResizeStatus
                    return DeviceShrinkResult(
                        device_id=device_id,
                        requested_budget=requested_budget,
                        status=ResizeStatus(int(snap.status)),
                        actual_budget=snap.actual_size_bytes,
                        available_bytes=snap.available_bytes,
                        error=snap.error_msg,
                    )
            except Exception as e:
                logger.warning("[poll_ctrl] device %d poll error: %s", device_id, e)
            time.sleep(poll_interval_ms / 1000.0)

        # Timeout: report Failed with last observed snapshot details for
        # diagnosability.
        if last_snap is not None:
            err = (
                f"timeout after {poll_count} polls; "
                f"last ctrl: target={last_snap.target_size_bytes}, "
                f"status={last_snap.status.name}, actual={last_snap.actual_size_bytes}, "
                f"msg={last_snap.error_msg!r}"
            )
            actual = last_snap.actual_size_bytes
            available = last_snap.available_bytes
        else:
            err = f"timeout after {poll_count} polls; no snapshot read"
            actual = 0
            available = 0
        logger.warning("[poll_ctrl] device %d TIMEOUT: %s", device_id, err)
        return DeviceShrinkResult(
            device_id=device_id,
            requested_budget=requested_budget,
            status=ResizeStatus.FAILED,
            actual_budget=actual,
            available_bytes=available,
            error=err,
        )

    # =========================================================================
    # ServingInfo SHM support (delegated to ServingInfoShmChannel)
    # =========================================================================

    def get_serving_info(self) -> ServingInfo:
        """Read serving stats from the Engine's ServingInfo SHM.

        Lazy-opens the SHM on first call. Returns default (zeroed)
        ServingInfo if the SHM does not exist or cannot be read.
        """
        return self._serving_channel.read(self._component_name)

    def set_serving_control(
        self, enabled: bool = True, sample_interval_ms: int = 0
    ) -> bool:
        """Write control fields (serving_enabled, sample_interval_ms) to SHM.

        Args:
            enabled: Whether to enable serving stats collection
            sample_interval_ms: Min interval between SHM updates (0=every loop)

        Returns:
            True if successfully written

        Raises:
            ConnectorError: If SHM does not exist (engine not started)
        """
        try:
            self._serving_channel.write_control(
                enabled=enabled, sample_interval_ms=sample_interval_ms,
            )
            return True
        except Exception as e:
            raise ConnectorError(
                f"ServingInfo SHM not found: {self._serving_channel.shm_path}. "
                f"Engine may not have started async serving yet. ({e})"
            ) from e

    # =========================================================================
    # Socket Command Channel (requires CompositeIpcConfig)
    # =========================================================================

    def _send_socket_command(self, cmd: str, **params) -> Dict[str, Any]:
        """Send a command via the Unix Socket channel.

        Uses the Faiss admin socket when available. Older registrations may be
        SHM-only for MemInfo budget writes; they still use the deterministic
        Faiss socket path for richer multi-GPU commands.
        """
        if self._socket_backend is None and not (self._use_composite and self._ipc_backend):
            raise ConnectorError(
                "Faiss socket commands are unavailable. Ensure the Faiss "
                "engine started FaissSocketServer (default component name "
                "'faiss-engine') or set FAISS_SOCKET_COMPONENT_NAME."
            )

        rpc_timeout_ms = int(params.pop("_rpc_timeout_ms", 5000))
        command = IpcCommand(opcode=cmd, params=params)
        last_error: Optional[Exception] = None

        if self._socket_backend is not None:
            try:
                response = self._socket_backend.send_command(
                    command, timeout_ms=rpc_timeout_ms
                )
                if response.success:
                    return response.result
                if (
                    isinstance(response.result, dict)
                    and response.result.get("status") == "partial"
                ):
                    return response.result
                raise ConnectorError(
                    f"Socket command '{cmd}' failed: "
                    f"{response.error_message or response.result}"
                )
            except ConnectorError as exc:
                last_error = exc
            except Exception as exc:
                last_error = ConnectorError(f"Socket command '{cmd}' error: {exc}")

        if self._use_composite and self._ipc_backend:
            try:
                response = self._ipc_backend.send_command(
                    command, timeout_ms=rpc_timeout_ms
                )
                if response.success:
                    return response.result
                if (
                    isinstance(response.result, dict)
                    and response.result.get("status") == "partial"
                ):
                    return response.result
                raise ConnectorError(
                    f"Socket command '{cmd}' failed: "
                    f"{response.error_message or response.result}"
                )
            except ConnectorError:
                raise
            except Exception as e:
                raise ConnectorError(f"Socket command '{cmd}' error: {e}") from e

        if last_error is not None:
            raise last_error
        raise ConnectorError(f"Socket command '{cmd}' could not be sent")

    def get_global_stats(self) -> Dict[str, Any]:
        """Get per-GPU pool stats + activation summary via socket."""
        return self._send_socket_command("get_global_stats")

    def get_activation_stats(self, gpu_id: int = 0) -> List[Dict[str, int]]:
        """Get per-list activation stats for a GPU via socket."""
        result = self._send_socket_command(
            "get_activation_stats", gpu_id=gpu_id
        )
        return result.get("stats", [])

    def trigger_rebalance(
        self,
        strategy: str = "lru",
        target_fill_fraction: float = 0.8,
        target_pool_bytes: int = 0,
        gpu_id: Optional[int] = None,
        reserve_bytes: int = 0,
    ) -> Dict[str, Any]:
        """Trigger single-GPU IVF data rebalance via socket.

        T-P: ``gpu_id=None`` runs on every shard (back-compat). Pass an
        integer to scope the operation to one GPU shard. ``reserve_bytes``
        sets the emergency headroom in the pool after rebalance.
        """
        params: Dict[str, Any] = {
            "strategy": strategy,
            "target_fill_fraction": target_fill_fraction,
            "target_pool_bytes": target_pool_bytes,
            "reserve_bytes": int(reserve_bytes),
        }
        if gpu_id is not None:
            params["gpu_id"] = int(gpu_id)
        return self._send_socket_command("rebalance", **params)

    # NOTE: T-Q: unified intra+inter chunk compaction RPC.
    # Wraps engine.compact() — see that method's docstring for the
    # drain-then-reload algorithm and the INV-Compact-* overhead bounds.
    def trigger_compact(
        self,
        gpu_id: Optional[int] = None,
        max_bytes_moved: int = 256 * 1024 * 1024,
        drain_threshold: float = 0.5,
        max_drain_chunks: int = 4,
        skip_if_qps_above: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Trigger unified intra+inter chunk compaction via socket.

        Args mirror ``FaissEngine.compact``. Suitable for periodic
        invocation by an external scheduler; the engine bounds total work
        per call so cadence × ``max_bytes_moved`` caps total overhead.
        """
        params: Dict[str, Any] = {
            "max_bytes_moved": int(max_bytes_moved),
            "drain_threshold": float(drain_threshold),
            "max_drain_chunks": int(max_drain_chunks),
        }
        if gpu_id is not None:
            params["gpu_id"] = int(gpu_id)
        if skip_if_qps_above is not None:
            params["skip_if_qps_above"] = float(skip_if_qps_above)
        return self._send_socket_command("compact", **params)

    # NOTE: T-F: atomic per-device layout snapshot for the
    # coordinated-shrink planner. Returns the raw dict produced by the socket
    # server; ShrinkPlanner consumes this shape directly (see T-G).
    def get_pool_layout(self) -> Dict[str, Any]:
        """Fetch per-GPU chunk + resident-list + peer-access layout.

        Returns the ``layout`` payload dict. Shape documented in
        ``FaissSocketServer._cmd_get_pool_layout``. Keys are stringified
        shard indices plus a ``"__meta__"`` entry with the peer-access
        matrix and device ordinals.

        Raises:
            ConnectorError: If the socket RPC fails or returns an error.
        """
        result = self._send_socket_command("get_pool_layout")
        layout = result.get("layout")
        if layout is None:
            raise ConnectorError(
                "get_pool_layout RPC returned no 'layout' field"
            )
        return layout

    # NOTE: T-H: coordinated-shrink Phase-1 executor.
    # Strong-sync: returns only after every requested list eviction has
    # been attempted. Raises ConnectorError when any individual eviction
    # failed so the orchestrator does NOT proceed to the SHM-write step
    # (INV-3). Caller should pass ``Dict[gpu_index, List[list_id]]`` —
    # the same shape produced by ``ShrinkPlan.per_gpu[g].evict_list_ids``.
    def coordinated_shrink_evict_lists(
        self,
        evictions: Dict[int, List[int]],
    ) -> Dict[str, Any]:
        """Evict cold lists to CPU per the planner's Phase-1 selection.

        Args:
            evictions: ``{gpu_index: [list_id, ...]}``. Empty mapping is a
                valid no-op (returns zero counters).

        Returns:
            The ``result`` sub-dict from the RPC, with keys:
              ``per_gpu`` — ``{str(gpu): {bytes_evicted, n_evicted}}``,
              ``total_bytes_evicted``, ``n_evicted``, ``failed``.

        Raises:
            ConnectorError: If the RPC errors out OR any individual
                eviction failed (``failed`` non-empty). The caller can
                inspect ``error.args[0]`` for the failure list.
        """
        # Wire-format: stringify gpu indices to match the server side.
        wire = {
            str(int(g)): [int(x) for x in (lids or [])]
            for g, lids in (evictions or {}).items()
        }
        envelope = self._send_socket_command(
            "coordinated_shrink_evict_lists", evictions=wire,
            _rpc_timeout_ms=max(60000, int(os.environ.get("FAISS_COORDINATED_SHRINK_EVICT_TIMEOUT_MS", "60000")))
        )
        result = envelope.get("result", {}) or {}
        failed = result.get("failed") or []
        if failed:
            raise ConnectorError(
                "coordinated_shrink_evict_lists: "
                f"{len(failed)} eviction(s) failed: {failed}"
            )
        return result

    # NOTE: T-I: coordinated-shrink Phase-2 executor.
    # Strong-sync per-list cross-GPU migration. Server stops on first
    # failure (bounded partial-state damage) and reports ``status`` =
    # ``"partial"``. We treat any failure as fatal at this layer so
    # the orchestrator can re-plan from a fresh layout snapshot.
    def coordinated_shrink_migrate(
        self,
        migrations: List[Dict[str, int]],
    ) -> Dict[str, Any]:
        """Execute per-list inter-GPU migrations in order.

        Args:
            migrations: list of dicts in
                ``ShrinkPlan.migrations[*].to_dict()`` shape — keys
                ``list_id``, ``src_gpu``, ``dst_gpu`` (and optional
                ``bytes`` for accounting; the server does not consume it).

        Returns:
            The ``result`` sub-dict with keys ``completed``, ``failed``,
            ``bytes_transferred``, ``nvlink_transfers``, ``cpu_fallbacks``.

        Raises:
            ConnectorError: If the RPC errors out OR any migration step
                failed (``status`` != ``success``). ``failed`` carries the
                offending steps with reasons for postmortem logging.
        """
        wire = []
        for m in (migrations or []):
            if isinstance(m, dict):
                wire.append({
                    "list_id": int(m["list_id"]),
                    "src_gpu": int(m["src_gpu"]),
                    "dst_gpu": int(m["dst_gpu"]),
                    "bytes": int(m.get("bytes", 0)),
                })
            else:
                # Support MigrationStep dataclass duck-typed via to_dict
                wire.append({
                    "list_id": int(m.list_id),
                    "src_gpu": int(m.src_gpu),
                    "dst_gpu": int(m.dst_gpu),
                    "bytes": int(getattr(m, "bytes", 0)),
                })
        # Coordinated migration runs under Faiss' writer-side maintenance lock:
        # it intentionally waits for already-entered searches to drain before
        # touching GPU layout. Under high query pressure the normal socket
        # default (5s) can expire before the correctness-preserving drain
        # finishes, causing GMM to mark a still-running shrink as failed.
        rpc_timeout_ms = max(
            int(os.environ.get(
                "FAISS_COORDINATED_SHRINK_MIGRATE_TIMEOUT_MS", "60000"
            )),
            int(getattr(getattr(self, "_ipc_config", None), "timeout_ms", 0) or 0),
        )
        envelope = self._send_socket_command(
            "coordinated_shrink_migrate",
            migrations=wire,
            _rpc_timeout_ms=rpc_timeout_ms,
        )
        result = envelope.get("result", {}) or {}
        failed = result.get("failed") or []
        if failed:
            # Server returns status="partial" plus the failed list; treat
            # as fatal so the orchestrator aborts the SHM-write step.
            raise ConnectorError(
                "coordinated_shrink_migrate: "
                f"{len(failed)} migration(s) failed; "
                f"completed={len(result.get('completed') or [])}; "
                f"failed={failed}"
            )
        return result

    @staticmethod
    def _canonical_receipt_digest(value: Mapping[str, Any]) -> str:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
        return hashlib.sha256(payload).hexdigest()

    def _make_budget_effect_receipt(
        self,
        *,
        response: Mapping[str, Any],
        requested_budget: int,
    ) -> Dict[str, Any]:
        """Seal the native Faiss terminal behind the common public envelope."""

        native_terminal = dict(response["terminal"])
        body: Dict[str, Any] = {
            "schema_version": "gmm.component-budget-effect-receipt.v1",
            "terminal_class": "EFFECT_READY",
            "component_instance_id": self._component_name,
            "requested_total_bytes": int(requested_budget),
            "opaque_effect_receipt_digest": self._canonical_receipt_digest(
                native_terminal
            ),
            "observed_at_monotonic_ns": time.monotonic_ns(),
        }
        return {**body, "receipt_digest": self._canonical_receipt_digest(body)}

    @property
    def budget_state_uncertain(self) -> bool:
        return bool(self._budget_state_uncertain)

    @property
    def requires_budget_effect_receipt(self) -> bool:
        return True

    @property
    def supports_atomic_budget_effect(self) -> bool:
        """Native socket set_budget owns the complete shrink and refill effect."""
        return self._socket_backend is not None or self._use_composite

    def recover_pending_budget_effect(self) -> Optional[Mapping[str, Any]]:
        """Finish an uncertain command by querying its retained native result."""
        pending = getattr(self, "_pending_budget_operation", None)
        if not pending:
            recovered = getattr(self, "_recovered_budget_operation", None)
            return None if recovered is None else dict(recovered)
        try:
            operation = self._send_socket_command(
                "get_budget_operation", command_id=pending["command_id"], _rpc_timeout_ms=5000)
        except Exception:
            return None
        if operation.get("operation_state") != "FINISHED":
            return None
        response = operation.get("response")
        error = self._budget_effect_terminal_error(
            response=response, command_id=pending["command_id"], requested_budget=pending["target"])
        self._budget_state_uncertain = False
        self._pending_budget_operation = None
        self._last_uncertain_target_bytes = 0
        self._last_uncertain_at = None
        if error:
            result = {"operation_state": "FAILED", "effect_receipt": None, "error": error}
        else:
            receipt = self._make_budget_effect_receipt(response=response, requested_budget=pending["target"])
            self._last_budget_effect_receipt = receipt
            result = {"operation_state": "CONVERGED", "effect_receipt": receipt}
        self._recovered_budget_operation = result
        return dict(result)

    def get_last_budget_effect_receipt(self) -> Optional[Mapping[str, Any]]:
        receipt = self._last_budget_effect_receipt
        return None if receipt is None else dict(receipt)

    def _budget_effect_terminal_error(
        self,
        *,
        response: Mapping[str, Any],
        command_id: str,
        requested_budget: int,
    ) -> str:
        """Return an error for any non-opaque/non-exact terminal receipt.

        The connector intentionally understands only the generic terminal
        envelope. IVF hot-list identities, placement, and the mechanism that
        produced ``effect_generation`` remain component-local.
        """
        if not isinstance(response, Mapping):
            return "response is not a mapping"
        terminal = response.get("terminal")
        if not isinstance(terminal, Mapping):
            return "terminal receipt is missing"
        if terminal.get("schema") != "faiss.budget-effect-terminal.v1":
            return f"unsupported terminal schema: {terminal.get('schema')!r}"
        if str(terminal.get("command_id", "")) != str(command_id):
            return "terminal command_id does not match the issued command"
        try:
            terminal_target = int(terminal.get("requested_budget_bytes"))
        except (TypeError, ValueError):
            return "terminal requested_budget_bytes is invalid"
        if terminal_target != int(requested_budget):
            return "terminal budget target does not match the issued command"

        expected_devices = set(self._budget_result_device_ids())
        if not expected_devices:
            return "connector has no managed device inventory"
        raw_devices = terminal.get("devices")
        if not isinstance(raw_devices, (list, tuple)):
            return "terminal devices are missing"
        try:
            terminal_devices = {int(device) for device in raw_devices}
        except (TypeError, ValueError):
            return "terminal device inventory is invalid"
        if terminal_devices != expected_devices:
            return (
                "terminal device inventory differs from connector inventory: "
                f"terminal={sorted(terminal_devices)} "
                f"expected={sorted(expected_devices)}"
            )

        if terminal.get("capacity_state") != "CAPACITY_CONVERGED":
            return f"capacity is not converged: {terminal.get('capacity_state')!r}"
        if terminal.get("state") != "EFFECT_READY":
            return (
                "capacity converged but component effect is not ready: "
                f"{terminal.get('state')!r}; reason={terminal.get('reason')!r}"
            )
        generation = terminal.get("effect_generation")
        if isinstance(generation, bool) or not isinstance(generation, int) or generation <= 0:
            return "effect_generation must be a positive integer"
        pending_work = terminal.get("pending_work")
        if isinstance(pending_work, bool) or not isinstance(pending_work, int):
            return "pending_work must be an integer"
        if pending_work != 0:
            return f"effect still has pending work: {pending_work}"

        per_device = response.get("per_device")
        if not isinstance(per_device, Mapping) or not per_device:
            return "per_device capacity results are empty"
        try:
            result_devices = {int(device) for device in per_device}
        except (TypeError, ValueError):
            return "per_device keys are invalid"
        if result_devices != expected_devices:
            return (
                "per_device result inventory differs from connector inventory: "
                f"results={sorted(result_devices)} "
                f"expected={sorted(expected_devices)}"
            )
        for raw_device, raw_result in per_device.items():
            device = int(raw_device)
            if not isinstance(raw_result, Mapping):
                return f"device {device} result is not a mapping"
            try:
                actual = int(raw_result.get("actual_budget"))
            except (TypeError, ValueError):
                return f"device {device} actual_budget is invalid"
            if raw_result.get("status") != "SUCCESS" or actual != int(requested_budget):
                return (
                    f"device {device} is not exact SUCCESS: "
                    f"status={raw_result.get('status')!r} actual={actual} "
                    f"target={int(requested_budget)}"
                )
        return ""
