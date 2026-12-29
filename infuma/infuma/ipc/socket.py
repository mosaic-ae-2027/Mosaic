"""
Unix Domain Socket IPC Backend (kvcached-style).

Implements IPC using Unix domain sockets with pickle-based message protocol.
Uses asyncio for non-blocking communication.
"""

import asyncio
import os
import pickle
import socket
import uuid
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from typing import Any, Dict, Optional

from ..exceptions import IpcError, IpcTimeoutError
from ..types import ComponentStatus, IpcCommand, IpcResponse, MemoryInfo, SocketIpcConfig
from .base import IpcBackend


def _run_coro_sync(coro):
    """Run *coro* from sync code even when an asyncio loop is already running.

    JSON-RPC invokes synchronous handlers from ``async handle_client``; nested
    :func:`asyncio.run` is invalid in that context. A worker thread with its
    own event loop runs the coroutine instead.

    Raises:
        Same exceptions as awaiting *coro* would raise.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro)

    def _runner():
        return asyncio.run(coro)

    with ThreadPoolExecutor(max_workers=1) as pool:
        return pool.submit(_runner).result()


class UnixSocketBackend(IpcBackend):
    """Unix domain socket implementation (kvcached-style).

    Uses asyncio.open_unix_connection and pickle-based message protocol.
    Compatible with kvcached tp_ipc_util pattern.

    Message format:
    - 4 bytes: message length (big-endian)
    - N bytes: pickle-serialized message dict
    """

    def __init__(self, component_name: str, config: SocketIpcConfig, ipc_name: Optional[str] = None):
        super().__init__(component_name, config)
        self._socket_dir = config.socket_dir
        self._tp_size = config.tp_size
        self._default_timeout_ms = config.timeout_ms
        self._ipc_name = ipc_name  # KVCached-style IPC name for compatible socket paths
        self._socket_paths: list[str] = []
        self._reader: Optional[asyncio.StreamReader] = None
        self._writer: Optional[asyncio.StreamWriter] = None
        self._lock = asyncio.Lock()

    def _get_socket_path(self, rank: int = 0) -> str:
        """Get socket path for a specific worker rank.

        If ipc_name is set, uses kvcached-compatible naming:
        /tmp/kvcached-tp-{ipc_name}-{hash8}/w{rank}.sock

        Otherwise uses InfUMA default naming:
        {socket_dir}/{component_name}-{hash8}/w{rank}.sock
        """
        if self._ipc_name:
            # KVCached-compatible socket path
            # Matches kvcached/tp_ipc_util.py: get_worker_socket_path()
            suffix = uuid.uuid5(uuid.NAMESPACE_DNS, self._ipc_name).hex[:8]
            socket_dir = os.path.join("/tmp", f"kvcached-tp-{self._ipc_name}-{suffix}")
        else:
            # InfUMA default socket path
            suffix = uuid.uuid5(uuid.NAMESPACE_DNS, self._component_name).hex[:8]
            socket_dir = os.path.join(self._socket_dir, f"{self._component_name}-{suffix}")

        socket_path = os.path.join(socket_dir, f"w{rank}.sock")

        # Validate path length (108 char limit on Linux)
        if len(socket_path) > 108:
            raise IpcError(f"Socket path too long ({len(socket_path)} chars, max 108): {socket_path}")

        return socket_path

    def connect(self) -> None:
        """Establish connection to the component via Unix socket."""
        if self._connected:
            return

        # Ensure socket directory exists
        socket_path = self._get_socket_path(0)
        socket_dir = os.path.dirname(socket_path)
        os.makedirs(socket_dir, exist_ok=True)

        self._socket_paths = [self._get_socket_path(i) for i in range(self._tp_size)]
        self._connected = True

    def disconnect(self) -> None:
        """Close connection and cleanup resources."""
        if self._writer:
            try:
                self._writer.close()
            except Exception:
                pass
            self._writer = None

        self._reader = None
        self._connected = False

    def _send_msg(self, sock: socket.socket, msg: Dict[str, Any]) -> None:
        """Send a message through the socket.

        Args:
            sock: Socket to send through
            msg: Message dictionary to send

        Raises:
            IpcError: If send fails
        """
        try:
            data = pickle.dumps(msg)
            sock.sendall(len(data).to_bytes(4, 'big') + data)
        except Exception as e:
            raise IpcError(f"Failed to send message: {e}") from e

    def _recv_msg(self, sock: socket.socket, timeout_ms: int) -> Dict[str, Any]:
        """Receive a message from the socket.

        Args:
            sock: Socket to receive from
            timeout_ms: Timeout in milliseconds

        Returns:
            Received message dictionary

        Raises:
            IpcTimeoutError: If receive times out
            IpcError: If receive fails
        """
        sock.settimeout(timeout_ms / 1000.0)

        try:
            # Read length
            length_bytes = sock.recv(4)
            if not length_bytes:
                raise IpcError("Connection closed while reading length")
            if len(length_bytes) != 4:
                raise IpcError(f"Incomplete length bytes: got {len(length_bytes)} bytes")

            length = int.from_bytes(length_bytes, 'big')
            if length <= 0 or length > 100 * 1024 * 1024:  # Max 100MB
                raise IpcError(f"Invalid message length: {length}")

            # Read data
            data = b""
            while len(data) < length:
                chunk = sock.recv(length - len(data))
                if not chunk:
                    raise IpcError("Connection closed while reading data")
                data += chunk

            return pickle.loads(data)
        except socket.timeout:
            raise IpcTimeoutError("recv", timeout_ms)
        except Exception as e:
            raise IpcError(f"Failed to receive message: {e}") from e

    async def _async_send_and_receive(
        self,
        socket_path: str,
        message: Dict[str, Any],
        timeout_ms: int
    ) -> Dict[str, Any]:
        """Send a message to a worker and receive response asynchronously.

        Args:
            socket_path: Path to Unix socket
            message: Message to send
            timeout_ms: Timeout in milliseconds

        Returns:
            Response message dictionary
        """
        try:
            reader, writer = await asyncio.wait_for(
                asyncio.open_unix_connection(socket_path),
                timeout=timeout_ms / 1000.0
            )

            try:
                # Send message
                data = pickle.dumps(message)
                writer.write(len(data).to_bytes(4, 'big') + data)
                await writer.drain()

                # Receive response
                length_bytes = await asyncio.wait_for(
                    reader.readexactly(4),
                    timeout=timeout_ms / 1000.0
                )
                length = int.from_bytes(length_bytes, 'big')

                response_data = await asyncio.wait_for(
                    reader.readexactly(length),
                    timeout=timeout_ms / 1000.0
                )

                return pickle.loads(response_data)
            finally:
                writer.close()
                await writer.wait_closed()
        except asyncio.TimeoutError:
            raise IpcTimeoutError("async_send", timeout_ms, {"socket": socket_path})
        except Exception as e:
            raise IpcError(f"Async send/receive failed: {e}") from e

    async def _broadcast_command(
        self,
        message: Dict[str, Any],
        timeout_ms: int
    ) -> list[Dict[str, Any]]:
        """Broadcast command to all TP workers concurrently.

        Args:
            message: Message to broadcast
            timeout_ms: Timeout in milliseconds

        Returns:
            List of responses from each worker
        """
        tasks = [
            self._async_send_and_receive(path, message, timeout_ms)
            for path in self._socket_paths
        ]

        results = await asyncio.gather(*tasks, return_exceptions=True)

        responses = []
        for i, result in enumerate(results):
            if isinstance(result, Exception):
                raise IpcError(f"Worker {i} failed: {result}") from result
            responses.append(result)

        return responses

    def send_command(self, command: IpcCommand, timeout_ms: int) -> IpcResponse:
        """Send command and wait for response via Unix socket.

        For TP size > 1, broadcasts to all workers.

        Args:
            command: The IPC command to send
            timeout_ms: Maximum time to wait for response

        Returns:
            IpcResponse containing the result
        """
        if not self._connected:
            raise IpcError("Not connected")

        # Convert to kvcached-style message
        message = {
            "cmd": command.opcode,
            **command.params
        }

        try:
            if self._tp_size > 1:
                responses = _run_coro_sync(
                    self._broadcast_command(message, timeout_ms)
                )
                # Aggregate responses
                all_success = all(r.get("status") == "success" for r in responses)
                return IpcResponse(
                    success=all_success,
                    result=responses,
                    error_message=None if all_success else "Some workers failed"
                )
            else:
                response = _run_coro_sync(
                    self._async_send_and_receive(
                        self._socket_paths[0],
                        message,
                        timeout_ms
                    )
                )
                return IpcResponse(
                    success=response.get("status") == "success",
                    result=response,
                    error_message=(
                        response.get("message")
                        or response.get("error")
                        or str(response)
                    )
                    if response.get("status") != "success"
                    else None,
                )
        except Exception as e:
            raise IpcError(f"Command failed: {e}") from e

    def query_status(self) -> ComponentStatus:
        """Query component health and status."""
        try:
            # Try to send a ping command
            response = self.send_command(
                IpcCommand(opcode="kv_tensors_created", params={}),
                timeout_ms=1000
            )
            state = "healthy" if response.success else "degraded"
        except Exception as e:
            return ComponentStatus(
                name=self._component_name,
                component_type=None,
                state="error",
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
            memory_used_bytes=0,
            memory_total_bytes=0
        )

    def get_memory_stats(self) -> MemoryInfo:
        """Socket backend cannot expose MemoryInfo without an SHM channel.

        Mirrors the failure mode of :py:meth:`get_mem_info` so callers see a
        clear error instead of a silent-zero stat dict (which previously made
        utilization computations show 0/0 = NaN). Use SharedMemoryBackend
        or CompositeBackend when memory accounting is needed.
        """
        raise IpcError(
            "MemoryInfo is unavailable for UnixSocketBackend; "
            "use a SHM-capable backend (SharedMemoryBackend/CompositeBackend)"
        )

    def get_mem_info(self):
        """Socket backend does not expose SHM MemInfoStruct."""
        raise IpcError(
            "MemInfoStruct is unavailable for UnixSocketBackend; "
            "use a SHM-capable backend (SharedMemoryBackend/CompositeBackend)"
        )

    def get_service_info(self):
        """Socket backend does not expose SHM ServiceInfoStruct."""
        raise IpcError(
            "ServiceInfoStruct is unavailable for UnixSocketBackend; "
            "use a SHM-capable backend (SharedMemoryBackend/CompositeBackend)"
        )

    # NOTE: Socket backend does not support SHM field writes
    def set_mem_info_field(self, field_name: str, value: int) -> None:
        """Socket backend does not support SHM field writes."""
        raise IpcError(
            "set_mem_info_field is not supported by UnixSocketBackend; "
            "use a SHM-capable backend (SharedMemoryBackend/CompositeBackend)"
        )
