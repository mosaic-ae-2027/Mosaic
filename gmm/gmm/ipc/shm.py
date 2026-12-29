"""
POSIX Shared Memory IPC Backend.

Implements IPC using POSIX shared memory (shm_open), memory-mapped files (mmap),
and fcntl-based file locking for synchronization.
"""

import ctypes
import fcntl
import logging
import mmap
import os
import struct
import time
import uuid
from datetime import datetime
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

from ..exceptions import IpcError, IpcProtocolError, IpcTimeoutError
from ..types import (
    ComponentStatus,
    IpcCommand,
    IpcResponse,
    MemoryInfo,
    ShmIpcConfig,
    ShmStateField,
    ShmStateLayout,
    MEM_INFO_FIELDS,
)
from .base import IpcBackend


class SharedMemoryBackend(IpcBackend):
    """POSIX shared memory implementation.

    Supports dual-channel architecture:
    - Command Channel: Used to send control commands, compatible with Faiss
    - State Channel: Used to read component state (MemInfoStruct + ServiceInfoStruct)

    IPC Command Structure (32 bytes, little-endian):
    - magic (uint32): 0x4956464C ("IVFL") or configurable
    - version (uint32): 1
    - state (uint32): 0=Idle, 1=Pending, 2=Done, 3=Error
    - opcode (uint32): command specific
    - listId (int64): Target ID
    - result (int64): Return value
    """

    # States
    STATE_IDLE = 0
    STATE_PENDING = 1
    STATE_DONE = 2
    STATE_ERROR = 3

    def __init__(self, component_name: str, config: ShmIpcConfig):
        super().__init__(component_name, config)
        self._config = config
        self._shm_prefix = config.shm_prefix
        self._device_ids = config.device_ids

        # Command Channel resources (Command Channel - Faiss compatible)
        self._cmd_shm_name: Optional[str] = None
        self._cmd_fd: int = -1
        self._cmd_mmap: Optional[mmap.mmap] = None

        # State Channel resources (State Channel - generic)
        self._state_shm_name: Optional[str] = None
        self._state_fd: int = -1
        self._state_mmap: Optional[mmap.mmap] = None
        self._state_layout: Optional[ShmStateLayout] = config.state_layout
        # NOTE: Track readonly flag for _write_state_field guard
        self._state_readonly: bool = getattr(config, 'state_shm_readonly', False)

        if self._state_layout is not None:
            self._validate_state_layout(self._state_layout)

    def _validate_state_layout(self, layout: ShmStateLayout) -> None:
        """Validate that the SHM state layout satisfies protocol contracts.

        Enforces that MemInfoStruct required fields exist with exact layout.
        """
        # Any component that declares a state_layout MUST expose required MemInfoStruct fields.
        for required in MEM_INFO_FIELDS:
            actual = layout.get_field(required.name)
            if actual is None:
                raise IpcProtocolError(
                    f"State layout missing required MemInfoStruct field: {required.name}"
                )
            if (
                actual.offset != required.offset
                or actual.size != required.size
                or actual.dtype != required.dtype
            ):
                raise IpcProtocolError(
                    "State layout MemInfoStruct field mismatch for "
                    f"{required.name}: expected (offset={required.offset}, "
                    f"size={required.size}, dtype={required.dtype}), got "
                    f"(offset={actual.offset}, size={actual.size}, dtype={actual.dtype})"
                )

    def _get_libc(self) -> ctypes.CDLL:
        """Get libc handle for shm operations."""
        return ctypes.CDLL("libc.so.6", use_errno=True)

    def _shm_open(self, name: str, size: int) -> int:
        """Create/open shared memory segment.

        Args:
            name: Shared memory name (must start with "/")
            size: Size in bytes

        Returns:
            File descriptor

        Raises:
            IpcError: If shm_open or ftruncate fails
        """
        if not name.startswith("/"):
            raise IpcError(f"shm name must start with '/': {name}")
        if size <= 0:
            raise IpcError(f"size must be > 0: {size}")

        libc = self._get_libc()

        shm_open_fn = libc.shm_open
        shm_open_fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        shm_open_fn.restype = ctypes.c_int

        fd = shm_open_fn(name.encode("utf-8"), os.O_CREAT | os.O_RDWR, 0o666)
        if fd < 0:
            err = ctypes.get_errno()
            raise IpcError(f"shm_open failed for {name}: errno={err}")

        ftruncate_fn = libc.ftruncate
        ftruncate_fn.argtypes = [ctypes.c_int, ctypes.c_long]
        ftruncate_fn.restype = ctypes.c_int

        if ftruncate_fn(fd, size) != 0:
            err = ctypes.get_errno()
            os.close(fd)
            raise IpcError(f"ftruncate failed for {name}: errno={err}")

        return fd

    def _shm_open_existing(self, name: str, min_size: int, readonly: bool = False) -> int:
        """Open an existing shared memory segment without creating/truncating it.

        This is required when the SHM segment is produced by an external component
        (e.g., faiss creates /faiss_gpu_pool_meminfo_{device}).

        Args:
            name: Shared memory name (must start with "/")
            min_size: Minimum expected size in bytes
            readonly: If True, open with O_RDONLY for read-only access.
                     This is useful when the SHM is owned by another user/process
                     and we only need to read statistics.
        """
        if not name.startswith("/"):
            raise IpcError(f"shm name must start with '/': {name}")
        if min_size <= 0:
            raise IpcError(f"min_size must be > 0: {min_size}")

        libc = self._get_libc()
        shm_open_fn = libc.shm_open
        shm_open_fn.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
        shm_open_fn.restype = ctypes.c_int

        # Use O_RDONLY if readonly flag is set, otherwise O_RDWR
        flags = os.O_RDONLY if readonly else os.O_RDWR
        fd = shm_open_fn(name.encode("utf-8"), flags, 0o666)
        if fd < 0:
            err = ctypes.get_errno()
            raise IpcError(f"shm_open(existing) failed for {name}: errno={err}")

        try:
            st = os.fstat(fd)
            if st.st_size < min_size:
                raise IpcError(
                    f"shm segment {name} too small: {st.st_size} < {min_size}"
                )
        except Exception:
            os.close(fd)
            raise

        return fd

    def _shm_unlink(self, name: str) -> None:
        """Remove shared memory segment."""
        libc = self._get_libc()
        shm_unlink_fn = libc.shm_unlink
        shm_unlink_fn.argtypes = [ctypes.c_char_p]
        shm_unlink_fn.restype = ctypes.c_int
        shm_unlink_fn(name.encode("utf-8"))

    def _pack_command(
        self,
        state: int = STATE_IDLE,
        opcode: int = 0,
        list_id: int = 0,
        result: int = 0
    ) -> bytes:
        """Pack IPC command structure to bytes.

        Uses configurable struct format from ShmIpcConfig.
        """
        return struct.pack(
            self._config.command_struct_format,
            self._config.command_magic,
            self._config.command_version,
            state,
            opcode,
            list_id,
            result
        )

    def _unpack_command(self, buf: bytes) -> Dict[str, int]:
        """Unpack IPC command structure from bytes (command channel)."""
        expected_size = self._config.command_struct_size
        if len(buf) != expected_size:
            raise IpcProtocolError(
                f"Buffer size mismatch: expected {expected_size}, got {len(buf)}"
            )

        magic, version, state, opcode, list_id, result = struct.unpack(
            self._config.command_struct_format, buf
        )
        return {
            "magic": magic,
            "version": version,
            "state": state,
            "opcode": opcode,
            "list_id": list_id,
            "result": result,
        }

    def _generate_shm_name(self, suffix: str = "") -> str:
        """Generate unique shared memory name.

        Args:
            suffix: Optional suffix for distinguishing command and state channels
        """
        base = f"{self._shm_prefix}_{uuid.uuid4().hex}"
        if suffix:
            return f"{base}{suffix}"
        return base

    def connect(self) -> None:
        """Establish connection to the component via shared memory.

        Connect command channel (always created) and optional state channel (if layout is configured).
        """
        if self._connected:
            return

        # Connect command channel (Faiss-compatible)
        try:
            self._cmd_shm_name = self._generate_shm_name(suffix="")
            self._cmd_fd = self._shm_open(
                self._cmd_shm_name,
                self._config.command_struct_size
            )
            self._cmd_mmap = mmap.mmap(
                self._cmd_fd,
                self._config.command_struct_size,
                flags=mmap.MAP_SHARED,
                prot=mmap.PROT_READ | mmap.PROT_WRITE
            )
        except Exception as e:
            self.disconnect()
            raise IpcError(f"Command channel connection failed: {e}") from e

        # Connect state channel (optional, if layout configured)
        if self._state_layout and self._state_layout.total_size > 0:
            try:
                self._validate_state_layout(self._state_layout)
                device_id = int(self._device_ids[0]) if self._device_ids else 0
                if self._config.state_shm_suffix == "" and len(self._device_ids) == 0:
                    self._state_shm_name = self._shm_prefix
                else:
                    self._state_shm_name = (
                        f"{self._shm_prefix}{self._config.state_shm_suffix}_{device_id}"
                    )

                readonly = getattr(self._config, 'state_shm_readonly', False)
                try:
                    self._state_fd = self._shm_open_existing(
                        self._state_shm_name, self._state_layout.total_size, readonly=readonly
                    )
                except IpcError as open_err:
                    if not readonly and "errno=13" in str(open_err):
                        # EACCES: SHM owned by another user (e.g. root).
                        # Fall back to read-only so get_memory_stats() works;
                        # set_memory_budget() will raise at call time.
                        logger.debug(
                            "State channel O_RDWR denied for '%s' (shm=%s), "
                            "falling back to read-only",
                            self._component_name, self._state_shm_name,
                        )
                        readonly = True
                        self._state_fd = self._shm_open_existing(
                            self._state_shm_name, self._state_layout.total_size, readonly=True
                        )
                    else:
                        raise
                self._state_readonly = readonly

                prot = mmap.PROT_READ if readonly else (mmap.PROT_READ | mmap.PROT_WRITE)
                self._state_mmap = mmap.mmap(
                    self._state_fd,
                    self._state_layout.total_size,
                    flags=mmap.MAP_SHARED,
                    prot=prot
                )
            except Exception as e:
                logger.warning(
                    "State channel connection failed for '%s' (shm=%s): %s",
                    self._component_name, self._state_shm_name or self._shm_prefix, e,
                )

        self._connected = True

    def is_state_connected(self) -> bool:
        """Return True if the state channel SHM is successfully mapped."""
        return self._state_mmap is not None

    def disconnect(self) -> None:
        """Close connection and cleanup resources."""
        # Cleanup command channel
        if self._cmd_mmap is not None:
            try:
                self._cmd_mmap.close()
            except Exception:
                pass
            self._cmd_mmap = None

        if self._cmd_fd >= 0:
            try:
                os.close(self._cmd_fd)
            except Exception:
                pass
            self._cmd_fd = -1

        if self._cmd_shm_name:
            try:
                self._shm_unlink(self._cmd_shm_name)
            except Exception:
                pass
            self._cmd_shm_name = None

        # Cleanup state channel
        if self._state_mmap is not None:
            try:
                self._state_mmap.close()
            except Exception:
                pass
            self._state_mmap = None

        if self._state_fd >= 0:
            try:
                os.close(self._state_fd)
            except Exception:
                pass
            self._state_fd = -1

        # State channel SHM is externally owned (created by Faiss server /
        # kvcached engine). Never unlink -- only close our fd/mmap handles.
        if self._state_shm_name:
            self._state_shm_name = None

        self._connected = False

    def send_command(self, command: IpcCommand, timeout_ms: int) -> IpcResponse:
        """Send command and wait for response via shared memory.

        Uses the command channel (Faiss-compatible IPC struct) for control commands.

        Args:
            command: The IPC command to send
            timeout_ms: Maximum time to wait for response

        Returns:
            IpcResponse containing the result

        Raises:
            IpcTimeoutError: If command times out
            IpcProtocolError: If protocol error occurs
            IpcError: For other IPC errors
        """
        if not self._connected:
            raise IpcError("Not connected")

        if not self._cmd_mmap:
            raise IpcError("Command channel not mapped")

        # Convert generic command to configured IPC format
        opcode = self._map_opcode(command.opcode)
        list_id = command.params.get("list_id", 0)

        # Write command with Pending state
        self._cmd_mmap.seek(0)
        self._cmd_mmap.write(self._pack_command(
            state=self.STATE_PENDING,
            opcode=opcode,
            list_id=list_id
        ))
        self._cmd_mmap.flush()

        # Poll for completion
        start_time = time.time()
        poll_interval_s = 0.01  # 10 milliseconds

        while True:
            self._cmd_mmap.seek(0)
            buf = self._cmd_mmap.read(self._config.command_struct_size)
            cmd = self._unpack_command(buf)

            state = cmd["state"]

            if state == self.STATE_DONE:
                return IpcResponse(
                    success=True,
                    result=cmd["result"],
                    metadata={"list_id": cmd["list_id"]}
                )
            elif state == self.STATE_ERROR:
                return IpcResponse(
                    success=False,
                    error_message=f"Command failed with result={cmd['result']}"
                )
            elif state == self.STATE_IDLE:
                raise IpcProtocolError(
                    "Command state reverted to Idle unexpectedly"
                )
            elif state != self.STATE_PENDING:
                raise IpcProtocolError(f"Unknown IPC state: {state}")

            # Check timeout
            elapsed_ms = (time.time() - start_time) * 1000
            if elapsed_ms >= timeout_ms:
                raise IpcTimeoutError(
                    command.opcode,
                    timeout_ms,
                    {"component": self._component_name}
                )

            time.sleep(poll_interval_s)

    def _map_opcode(self, generic_opcode: str) -> int:
        """Map generic opcode to component-specific IPC opcode.

        Uses the opcode_map from ShmIpcConfig for flexible opcode translation.
        Returns 0 if opcode not found in mapping.
        """
        return self._config.opcode_map.get(generic_opcode, 0)

    def query_status(self) -> ComponentStatus:
        """Query component health and status."""
        # Check command channel connectivity
        if not self._connected or not self._cmd_mmap:
            return ComponentStatus(
                name=self._component_name,
                component_type=None,
                state="disconnected",
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0
            )

        # Check if memory stats are accessible (prefer state channel if available)
        try:
            if self._state_layout:
                mem_info = self.get_mem_info()
                state = "healthy"
                memory_used = mem_info.used_size
                memory_total = mem_info.total_size
            else:
                stats = self.get_memory_stats()
                state = "healthy" if stats.used_bytes >= 0 else "degraded"
                memory_used = stats.used_bytes
                memory_total = stats.total_bytes
        except Exception as e:
            state = "error"
            return ComponentStatus(
                name=self._component_name,
                component_type=None,
                state=state,
                last_heartbeat=datetime.now(),
                memory_used_bytes=0,
                memory_total_bytes=0,
                error_message=str(e)
            )

        return ComponentStatus(
            name=self._component_name,
            component_type=None,
            state=state,
            last_heartbeat=datetime.now(),
            memory_used_bytes=memory_used,
            memory_total_bytes=memory_total
        )

    def _unpack_field(self, raw: bytes, dtype: str) -> Any:
        """Unpack field value according to data type.

        Args:
            raw: Raw bytes data
            dtype: Data type identifier

        Returns:
            Unpacked Python value

        Raises:
            IpcError: If data type is not supported
        """
        if dtype == 'int8':
            return struct.unpack('b', raw)[0]
        elif dtype == 'int16':
            return struct.unpack('h', raw)[0]
        elif dtype == 'int32':
            return struct.unpack('i', raw)[0]
        elif dtype == 'int64':
            return struct.unpack('q', raw)[0]
        elif dtype == 'uint8':
            return struct.unpack('B', raw)[0]
        elif dtype == 'uint16':
            return struct.unpack('H', raw)[0]
        elif dtype == 'uint32':
            return struct.unpack('I', raw)[0]
        elif dtype == 'uint64':
            return struct.unpack('Q', raw)[0]
        elif dtype == 'float32':
            return struct.unpack('f', raw)[0]
        elif dtype == 'float64':
            return struct.unpack('d', raw)[0]
        elif dtype == 'bool':
            return struct.unpack('?', raw)[0]
        else:
            raise IpcError(f"Unsupported dtype: {dtype}")

    def _read_state_field(self, field: ShmStateField) -> Any:
        """Read a single field value from the state channel.

        Args:
            field: Field definition (name, offset, size, dtype)

        Returns:
            Unpacked value of the field
        """
        if not self._state_mmap:
            raise IpcError("State channel not mapped")

        self._state_mmap.seek(field.offset)
        raw = self._state_mmap.read(field.size)

        if len(raw) != field.size:
            raise IpcError(
                f"Failed to read field {field.name}: "
                f"expected {field.size} bytes, got {len(raw)}"
            )

        return self._unpack_field(raw, field.dtype)

    # NOTE: Added _pack_field/_write_state_field/set_mem_info_field
    # for set_memory_budget support. Mirror of _unpack_field/_read_state_field.
    def _pack_field(self, value: Any, dtype: str) -> bytes:
        """Pack a Python value into bytes according to data type.

        Args:
            value: Python value to pack
            dtype: Data type identifier

        Returns:
            Packed bytes

        Raises:
            IpcError: If data type is not supported
        """
        if dtype == 'int8':
            return struct.pack('b', value)
        elif dtype == 'int16':
            return struct.pack('h', value)
        elif dtype == 'int32':
            return struct.pack('i', value)
        elif dtype == 'int64':
            return struct.pack('q', value)
        elif dtype == 'uint8':
            return struct.pack('B', value)
        elif dtype == 'uint16':
            return struct.pack('H', value)
        elif dtype == 'uint32':
            return struct.pack('I', value)
        elif dtype == 'uint64':
            return struct.pack('Q', value)
        elif dtype == 'float32':
            return struct.pack('f', value)
        elif dtype == 'float64':
            return struct.pack('d', value)
        elif dtype == 'bool':
            return struct.pack('?', value)
        else:
            raise IpcError(f"Unsupported dtype: {dtype}")

    def _write_state_field(self, field: ShmStateField, value: Any) -> None:
        """Write a single field value to the state channel.

        Args:
            field: Field definition (name, offset, size, dtype)
            value: Value to write

        Raises:
            IpcError: If state channel is not mapped or is read-only
        """
        if not self._state_mmap:
            raise IpcError("State channel not mapped")
        if self._state_readonly:
            raise IpcError("State channel is read-only")

        raw = self._pack_field(value, field.dtype)
        if len(raw) != field.size:
            raise IpcError(
                f"Pack size mismatch for field {field.name}: "
                f"expected {field.size} bytes, got {len(raw)}"
            )
        self._state_mmap.seek(field.offset)
        self._state_mmap.write(raw)
        self._state_mmap.flush()

    def set_mem_info_field(self, field_name: str, value: int) -> None:
        """Write a single MemInfoStruct field to the state channel.

        Used by connectors to set memory budget (total_size) via SHM.

        Args:
            field_name: Field name (e.g., "total_size")
            value: Value to write

        Raises:
            IpcError: If field not found, state channel not configured, or write fails
        """
        if not self._state_layout:
            raise IpcError("State layout not configured")

        field = self._state_layout.get_field(field_name)
        if field is None:
            raise IpcError(f"Field '{field_name}' not found in state layout")

        self._write_state_field(field, value)

    def get_mem_info(self) -> MemoryInfo:
        """Read MemInfoStruct from the state channel.

        Reads the required fields: total_size, used_size, prealloc_size

        Returns:
            MemoryInfo memory information structure

        Raises:
            IpcError: If the state channel is not configured or the read fails
        """
        if not self._state_layout:
            raise IpcError("State layout not configured")

        if not self._state_mmap:
            raise IpcError("State channel not connected")

        # Enforce protocol: required fields must exist with canonical layout.
        self._validate_state_layout(self._state_layout)

        total_f = self._state_layout.get_field("total_size")
        used_f = self._state_layout.get_field("used_size")
        prealloc_f = self._state_layout.get_field("prealloc_size")

        if total_f is None or used_f is None or prealloc_f is None:
            # Should be impossible due to _validate_state_layout, keep defensive.
            raise IpcProtocolError("State layout missing required MemInfoStruct fields")

        total_size = self._read_state_field(total_f)
        used_size = self._read_state_field(used_f)
        prealloc_size = self._read_state_field(prealloc_f)
        fixed_size = 0
        pinned_size = 0
        utilization_hint = 0
        for field_name, target in (
            ("fixed_size", "fixed"),
            ("pinned_size", "pinned"),
            ("utilization_hint", "utilization_hint"),
        ):
            field = self._state_layout.get_field(field_name)
            if field is None:
                continue
            try:
                value = self._read_state_field(field)
            except Exception:
                continue
            if target == "fixed":
                fixed_size = value
            elif target == "pinned":
                pinned_size = value
            else:
                utilization_hint = value

        return MemoryInfo.from_shm_meminfo(
            total_size,
            used_size,
            prealloc_size,
            upper_bound_size=0,  # read by FaissConnector separately
            fixed_size=fixed_size,
            pinned_size=pinned_size,
            utilization_hint=utilization_hint,
        )

    # NOTE: Removed get_service_info (ServiceInfoStruct removed)

    def get_custom_state(self) -> Dict[str, Any]:
        """Get values of custom fields only.

        Only reads fields defined in ShmStateLayout.custom_fields.

        Returns:
            Dictionary mapping custom field names to their values.
            Returns an empty dictionary if no custom fields are configured.
        """
        if not self._state_layout:
            return {}

        if not self._state_mmap:
            return {}

        result: Dict[str, Any] = {}
        for field in self._state_layout.custom_fields:
            result[field.name] = self._read_state_field(field)

        return result

    def get_memory_stats(self) -> MemoryInfo:
        """Get memory statistics from component.

        Prefer to read from the state channel (if layout is configured),
        otherwise raise an error (protocol contract: any component must define MemInfoStruct).

        Returns:
            MemoryInfo with current memory usage
        """
        if not self._state_layout:
            raise IpcError("State layout not configured")
        if not self._state_mmap:
            raise IpcError("State channel not connected")

        return self.get_mem_info()
