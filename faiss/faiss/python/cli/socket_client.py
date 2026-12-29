# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""Unix socket client for ``FaissSocketServer``.

Spoken protocol: 4-byte big-endian length prefix + pickle-serialized dict.
Server side is [faiss_socket_server.py](../engine/faiss_socket_server.py).

Exposed commands used by faissctl:

  - ``ping()``
  - ``get_global_stats()``
  - ``get_pool_layout()`` — per-shard chunks + resident list IDs + peer-access
  - ``get_evicted_lists()`` — per-shard evicted list IDs
  - ``evict_lists(gpu_id, list_ids)`` — spill lists to CPU
  - ``load_lists(gpu_id, list_ids)`` — restore lists to GPU (unconditional)
  - ``compact(gpu_id=None, ...)`` — trigger defrag

Discovery: the server writes to
``<socket_dir>/<component_name>-<uuid5-8>/w0.sock`` (default
``/tmp/infuma/faiss-engine-<hash>/w0.sock``). ``find_faiss_socket()`` resolves
either a caller-supplied override or the deterministic path for the default
``faiss-engine`` name; multiple candidates are glob-scanned for resilience.
"""

from __future__ import annotations

import glob
import os
import pickle
import socket
import uuid
from typing import Any, Dict, List, Optional


_DEFAULT_SOCKET_DIR = "/tmp/infuma"
_DEFAULT_COMPONENT = "faiss-engine"


class FaissSocketError(RuntimeError):
    """Raised when socket RPC fails (connect, timeout, server error)."""


def _default_socket_path(
    component_name: str = _DEFAULT_COMPONENT,
    socket_dir: str = _DEFAULT_SOCKET_DIR,
) -> str:
    """Reproduce ``FaissSocketServer._make_socket_path`` deterministically."""
    suffix = uuid.uuid5(uuid.NAMESPACE_DNS, component_name).hex[:8]
    return os.path.join(socket_dir, f"{component_name}-{suffix}", "w0.sock")


def find_faiss_socket(
    override: Optional[str] = None,
    component_name: str = _DEFAULT_COMPONENT,
    socket_dir: str = _DEFAULT_SOCKET_DIR,
) -> Optional[str]:
    """Locate the live FaissSocketServer socket path.

    Resolution order:
      1. ``override`` if given (must exist)
      2. Deterministic path via uuid5(component_name) (must exist)
      3. Glob ``<socket_dir>/<component_name>-*/w0.sock`` — first hit wins

    Returns ``None`` when no candidate exists (caller should surface a
    helpful error).
    """
    if override:
        return override if os.path.exists(override) else None

    p = _default_socket_path(component_name, socket_dir)
    if os.path.exists(p):
        return p

    hits = sorted(glob.glob(os.path.join(socket_dir, f"{component_name}-*", "w0.sock")))
    return hits[0] if hits else None


class FaissSocketClient:
    """Synchronous, short-lived socket client for faissctl.

    Thread-safe only via "one client per call site" discipline: the
    connection is established in ``call()`` and closed on exit.
    """

    def __init__(
        self,
        socket_path: Optional[str] = None,
        component_name: str = _DEFAULT_COMPONENT,
        socket_dir: str = _DEFAULT_SOCKET_DIR,
        timeout_s: float = 10.0,
    ):
        resolved = find_faiss_socket(socket_path, component_name, socket_dir)
        if resolved is None:
            hint = socket_path or _default_socket_path(component_name, socket_dir)
            raise FaissSocketError(
                f"FaissSocketServer not found. Expected path: {hint}. "
                f"Is the Faiss engine running with socket_server_enabled=True?"
            )
        self._path = resolved
        self._timeout = float(timeout_s)

    @property
    def socket_path(self) -> str:
        return self._path

    # ------------------------------------------------------------------
    # Wire protocol
    # ------------------------------------------------------------------

    def call(self, message: Dict[str, Any]) -> Dict[str, Any]:
        """Send ``message`` and return the server response.

        Raises ``FaissSocketError`` on connect / IO / protocol failures.
        Server-level errors (``{"status": "error", "message": ...}``) are
        returned verbatim — caller decides how to surface them.
        """
        try:
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
                s.settimeout(self._timeout)
                s.connect(self._path)
                payload = pickle.dumps(message)
                s.sendall(len(payload).to_bytes(4, "big") + payload)

                length_bytes = _recv_exact(s, 4)
                length = int.from_bytes(length_bytes, "big")
                if length <= 0 or length > 100 * 1024 * 1024:
                    raise FaissSocketError(f"Bad response length: {length}")
                data = _recv_exact(s, length)
        except (OSError, socket.timeout) as exc:
            raise FaissSocketError(f"Socket IO failed ({self._path}): {exc}") from exc

        try:
            return pickle.loads(data)
        except Exception as exc:
            raise FaissSocketError(f"Failed to decode server response: {exc}") from exc

    # ------------------------------------------------------------------
    # Convenience wrappers — one per command used by faissctl
    # ------------------------------------------------------------------

    def ping(self) -> Dict[str, Any]:
        return self.call({"cmd": "ping"})

    def get_global_stats(self) -> Dict[str, Any]:
        return self.call({"cmd": "get_global_stats"})

    def get_pool_layout(self) -> Dict[str, Any]:
        return self.call({"cmd": "get_pool_layout"})

    def get_evicted_lists(self) -> Dict[str, Any]:
        return self.call({"cmd": "get_evicted_lists"})

    def evict_lists(self, gpu_id: int, list_ids: List[int]) -> Dict[str, Any]:
        return self.call({
            "cmd": "evict_lists",
            "gpu_id": int(gpu_id),
            "list_ids": [int(x) for x in list_ids],
        })

    def load_lists(self, gpu_id: int, list_ids: List[int]) -> Dict[str, Any]:
        return self.call({
            "cmd": "load_lists",
            "gpu_id": int(gpu_id),
            "list_ids": [int(x) for x in list_ids],
        })

    def compact(
        self,
        gpu_id: Optional[int] = None,
        max_bytes_moved: int = 256 * 1024 * 1024,
        drain_threshold: float = 0.5,
        max_drain_chunks: int = 4,
    ) -> Dict[str, Any]:
        msg: Dict[str, Any] = {
            "cmd": "compact",
            "max_bytes_moved": int(max_bytes_moved),
            "drain_threshold": float(drain_threshold),
            "max_drain_chunks": int(max_drain_chunks),
        }
        if gpu_id is not None:
            msg["gpu_id"] = int(gpu_id)
        return self.call(msg)


def _recv_exact(s: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = s.recv(n - len(buf))
        if not chunk:
            raise FaissSocketError(
                f"Connection closed before {n} bytes received (got {len(buf)})"
            )
        buf.extend(chunk)
    return bytes(buf)
