"""
Composite IPC Backend for components needing multiple IPC mechanisms.

Combines shared memory (for memory info) and Unix sockets (for control)
as used by KVCached components.
"""

import logging
from dataclasses import replace
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

from ..exceptions import IpcError
from ..types import (
    ComponentStatus,
    CompositeIpcConfig,
    IpcCommand,
    IpcResponse,
    MemoryInfo,
    ShmIpcConfig,
    SocketIpcConfig,
)
from .base import IpcBackend
from .shm import SharedMemoryBackend
from .socket import UnixSocketBackend


class CompositeBackend(IpcBackend):
    """Composite IPC backend combining SHM and sockets.

    Used by KVCached which needs:
    - SHM for memory information (MemInfoStruct)
    - Sockets for control commands (map/unmap)
    """

    def __init__(self, component_name: str, config: CompositeIpcConfig):
        super().__init__(component_name, config)
        self._config = config

        # Create SHM backend
        # Prefer passed shm_config (supports state_layout)
        if config.shm_config:
            shm_config = config.shm_config
        else:
            # Fallback: create default config using ipc_name
            # SHM naming: /{ipc_name}
            if not config.ipc_name:
                raise IpcError("ipc_name is required for KVCached CompositeBackend when shm_config is not provided")
            shm_prefix = f"/{config.ipc_name}"
            shm_config = ShmIpcConfig(
                shm_prefix=shm_prefix,
                device_ids=config.device_ids,
            )
        self._shm_backend = SharedMemoryBackend(component_name, shm_config)

        socket_config = SocketIpcConfig(
            socket_dir=config.socket_dir or "/tmp/infuma",
            tp_size=config.tp_size,
            timeout_ms=config.timeout_ms
        )
        # Pass ipc_name for kvcached-compatible socket paths
        self._socket_backend = UnixSocketBackend(component_name, socket_config, ipc_name=config.ipc_name)

    def connect(self) -> None:
        """Establish connections via both SHM and sockets."""
        if self._connected:
            return

        errors = []

        try:
            self._shm_backend.connect()
        except Exception as e:
            errors.append(f"SHM connection failed: {e}")

        try:
            self._socket_backend.connect()
        except Exception as e:
            errors.append(f"Socket connection failed: {e}")

        if errors:
            logger.error(
                "Composite connection failed for '%s': %s",
                self._component_name, "; ".join(errors),
            )
            self.disconnect()
            raise IpcError(f"Composite connection failed: {'; '.join(errors)}")

        self._connected = True

    def is_state_connected(self) -> bool:
        """Return True if the underlying SHM state channel is mapped."""
        return self._shm_backend.is_state_connected()

    def disconnect(self) -> None:
        """Close both connections."""
        try:
            self._shm_backend.disconnect()
        except Exception:
            pass

        try:
            self._socket_backend.disconnect()
        except Exception:
            pass

        self._connected = False

    def send_command(self, command: IpcCommand, timeout_ms: int) -> IpcResponse:
        """Send command via socket backend.

        Control commands go through sockets (not SHM).
        """
        if not self._connected:
            raise IpcError("Not connected")

        return self._socket_backend.send_command(command, timeout_ms)

    def query_status(self) -> ComponentStatus:
        """Query component health and status."""
        if not self._connected:
            return ComponentStatus(
                name=self._component_name,
                component_type=None,
                state="disconnected",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0
            )

        # Socket carries liveness (kv_tensors_created); MemInfo lives in SHM only.
        status = self._socket_backend.query_status()
        try:
            mem = self._shm_backend.get_memory_stats()
            return replace(
                status,
                memory_used_bytes=mem.used_bytes,
                memory_total_bytes=mem.total_bytes,
            )
        except Exception:
            return status

    def get_memory_stats(self) -> MemoryInfo:
        """Get memory statistics from SHM backend.

        Memory info comes from shared memory (MemInfoStruct).
        """
        if not self._connected:
            raise IpcError("Not connected")

        return self._shm_backend.get_memory_stats()

    def get_mem_info(self) -> MemoryInfo:
        """Read raw MemInfoStruct from SHM backend.

        NOTE: Unambiguous accessor that always returns the SHM
        ``total_size`` in ``total_bytes`` (see SharedMemoryBackend.get_mem_info).
        Exposed so callers that need the real budget (distinct from used+prealloc
        overloads) have a single entry point across SHM and Composite backends.
        """
        if not self._connected:
            raise IpcError("Not connected")

        return self._shm_backend.get_mem_info()

    def broadcast_map(self, offsets: list[int], timeout_ms: int = 5000) -> IpcResponse:
        """Broadcast map command to all TP workers.

        Specific to KVCached-style components.
        """
        return self.send_command(
            IpcCommand(opcode="map_to_kv_tensors", params={"offsets": offsets}),
            timeout_ms
        )

    def broadcast_unmap(self, offsets: list[int], timeout_ms: int = 5000) -> IpcResponse:
        """Broadcast unmap command to all TP workers.

        Specific to KVCached-style components.
        """
        return self.send_command(
            IpcCommand(opcode="unmap_from_kv_tensors", params={"offsets": offsets}),
            timeout_ms
        )

    # NOTE: Removed get_service_info (ServiceInfoStruct removed)

    def get_custom_state(self) -> Dict[str, Any]:
        """Get custom state fields from SHM state channel.

        Returns:
            Dictionary of custom field names to values
        """
        if not self._connected:
            return {}

        return self._shm_backend.get_custom_state()

    # NOTE: Delegate set_mem_info_field to SHM backend
    def set_mem_info_field(self, field_name: str, value: int) -> None:
        """Write a single MemInfoStruct field via SHM backend.

        Args:
            field_name: Field name (e.g., "total_size")
            value: Value to write
        """
        if not self._connected:
            raise IpcError("Not connected")

        self._shm_backend.set_mem_info_field(field_name, value)
