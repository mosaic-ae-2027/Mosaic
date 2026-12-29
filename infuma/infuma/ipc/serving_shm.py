"""
ServingInfo SHM Channel for reading/writing the 64-byte ServingInfo segment.

NOTE: Extracted from FaissConnector and KVCachedConnector to
eliminate ~100 lines of duplicate SHM open/read/write/close logic.

Convention-based paths:
  Faiss:    /dev/shm/faiss_serving_info_{device_id}
  KVCached: /dev/shm/kvcached_serving_info_{ipc_name}

Field ownership (matches infuma SERVING_INFO_FIELDS protocol):
  InfUMA writes control fields (offset 0-15): serving_enabled, sample_interval_ms
  Component writes data fields (offset 16-63): arrival_count..last_update_ts_us
"""

import logging
import mmap
import os
import struct
from typing import Optional

logger = logging.getLogger(__name__)

from ..types import SERVING_INFO_SHM_SIZE, ServingInfo


class ServingInfoShmChannel:
    """Read/write a 64-byte ServingInfo SHM segment.

    The SHM is created by the component process (Faiss Engine / kvcached).
    InfUMA opens it lazily on first read/write and closes on shutdown.
    InfUMA never unlinks the SHM (it is owned by the component).
    """

    _DATA_FMT = "=qqqqqqqq"  # 8 x int64 = 64 bytes (all fields)
    _CTRL_FMT = "=qq"        # 2 x int64 = 16 bytes (control fields only)

    def __init__(self, shm_path: str):
        self._shm_path = shm_path
        self._fd: int = -1
        self._mm: Optional[mmap.mmap] = None

    @property
    def shm_path(self) -> str:
        """The filesystem path to the ServingInfo SHM file."""
        return self._shm_path

    def is_open(self) -> bool:
        """Return True if the SHM segment is currently mapped."""
        return self._mm is not None

    def open(self) -> bool:
        """Lazy-open the ServingInfo SHM segment.

        Opens with O_RDWR so InfUMA can write control fields.
        Returns False if the SHM file does not exist (component not started).

        Returns:
            True if the SHM was opened (or was already open), False otherwise.
        """
        if self._mm is not None:
            return True
        if not os.path.exists(self._shm_path):
            return False
        try:
            self._fd = os.open(self._shm_path, os.O_RDWR)
            self._mm = mmap.mmap(self._fd, SERVING_INFO_SHM_SIZE)
            return True
        except Exception:
            logger.debug(
                "Failed to open ServingInfo SHM at %s", self._shm_path,
                exc_info=True,
            )
            if self._fd >= 0:
                try:
                    os.close(self._fd)
                except Exception:
                    pass
                self._fd = -1
            return False

    def close(self) -> None:
        """Close the mmap and fd handles. Does NOT unlink the SHM file."""
        if self._mm is not None:
            try:
                self._mm.close()
            except Exception:
                pass
            self._mm = None
        if self._fd >= 0:
            try:
                os.close(self._fd)
            except Exception:
                pass
            self._fd = -1

    def read(self, component_name: str) -> ServingInfo:
        """Read all fields from the ServingInfo SHM.

        Lazy-opens the SHM on first call. Returns a default (zeroed)
        ServingInfo if the SHM does not exist or cannot be read.

        Args:
            component_name: Component name to attach to the returned ServingInfo.

        Returns:
            ServingInfo with current field values.
        """
        if not self.open():
            return ServingInfo(component_name=component_name)
        try:
            self._mm.seek(0)
            data = self._mm.read(SERVING_INFO_SHM_SIZE)
            vals = struct.unpack(self._DATA_FMT, data)
            return ServingInfo(
                serving_enabled=vals[0],
                sample_interval_ms=vals[1],
                arrival_count=vals[2],
                completion_count=vals[3],
                pending_count=vals[4],
                batch_count=vals[5],
                last_batch_latency_us=vals[6],
                last_update_ts_us=vals[7],
                component_name=component_name,
            )
        except Exception:
            logger.debug(
                "Failed to read ServingInfo SHM at %s", self._shm_path,
                exc_info=True,
            )
            return ServingInfo(component_name=component_name)

    def write_control(self, enabled: bool = True, sample_interval_ms: int = 0) -> None:
        """Write control fields (serving_enabled, sample_interval_ms) to SHM.

        Args:
            enabled: Whether to enable serving stats collection.
            sample_interval_ms: Min interval between SHM updates (0=every loop).

        Raises:
            IpcError: If SHM cannot be opened or write fails.
        """
        from ..exceptions import IpcError

        if not self.open():
            raise IpcError(
                f"ServingInfo SHM not found: {self._shm_path}. "
                "Component may not be running."
            )
        try:
            self._mm.seek(0)
            self._mm.write(struct.pack(
                self._CTRL_FMT,
                1 if enabled else 0,
                int(sample_interval_ms),
            ))
            self._mm.flush()
        except Exception as e:
            raise IpcError(f"Failed to write serving control: {e}") from e
