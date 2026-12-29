# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

"""ServingInfo SHM writer for kvcached engine processes.

Creates a separate 64-byte POSIX SHM segment for serving performance stats.
Layout matches infuma SERVING_INFO_FIELDS protocol contract: 8 x int64 = 64 bytes.
Field ownership: InfUMA writes control fields (offset 0-15), kvcached writes data fields (offset 16-63).
"""

import mmap
import os
import struct
import threading
import time
from typing import Optional

from kvcached.cli.utils import ServingInfoStruct
from kvcached.utils import SHM_DIR, get_kvcached_logger

logger = get_kvcached_logger()


class ServingInfoWriter:
    """Writes serving performance stats to SHM for InfUMA consumption.

    SHM path: /dev/shm/kvcached_serving_info_{ipc_name}
    Layout: 8 x int64 = 64 bytes (matches infuma SERVING_INFO_FIELDS)

    Field ownership:
    - InfUMA writes control fields (offset 0-15): serving_enabled, sample_interval_ms
    - kvcached writes data fields (offset 16-63): arrival_count..last_update_ts_us
    """

    SHM_SIZE = ServingInfoStruct.SHM_SIZE  # 64 bytes
    _DATA_FMT = "=qqqqqq"  # 6 data fields at offset 16-63
    _CTRL_FMT = "=qq"  # 2 control fields at offset 0-15

    def __init__(self, ipc_name: str):
        self._ipc_name = ipc_name
        self._shm_path = os.path.join(SHM_DIR, f"kvcached_serving_info_{ipc_name}")
        self._fd: int = -1
        self._mm: Optional[mmap.mmap] = None
        self._lock = threading.Lock()

        # In-memory accumulators (protected by self._lock)
        self._arrival_count: int = 0
        self._completion_count: int = 0
        self._batch_count: int = 0
        self._last_batch_latency_us: int = 0

        # Throttle state (single-threaded access from scheduler loop)
        self._last_write_ts_us: int = 0

        self._open()

    def _open(self) -> None:
        """Create (or reopen) the SHM segment, zero-initialized.

        NOTE: InfUMA (a DIFFERENT user than the container-owned
        kvcached process) must be able to write the control fields at offset
        0-15. The ``0o666`` mode on :py:func:`os.open` is masked by the
        calling process' umask (commonly ``022``), which silently yields
        ``0o644`` and breaks InfUMA's ``serving enable``. Reset umask to 0
        around the create-call so ``0o666`` is honored verbatim, then
        ``os.chmod`` defensively in case the file already exists from a
        previous run with a stricter umask.
        """
        old_umask = os.umask(0)
        try:
            fd = os.open(self._shm_path, os.O_CREAT | os.O_RDWR, 0o666)
        finally:
            os.umask(old_umask)
        try:
            os.fchmod(fd, 0o666)
        except OSError:
            # Best-effort: if fchmod fails (e.g., owned by another user from
            # a prior run), InfUMA will still surface a clear error.
            pass
        os.ftruncate(fd, self.SHM_SIZE)
        self._fd = fd
        self._mm = mmap.mmap(fd, self.SHM_SIZE)
        # Zero-initialize all fields
        self._mm.seek(0)
        self._mm.write(b"\x00" * self.SHM_SIZE)
        self._mm.flush()
        logger.info(f"ServingInfo SHM created at {self._shm_path}")

    def close(self) -> None:
        """Close mmap, fd, and unlink the SHM segment."""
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
        try:
            os.unlink(self._shm_path)
        except OSError:
            pass

    def record_arrival(self, count: int = 1) -> None:
        """Increment arrival counter. Thread-safe."""
        with self._lock:
            self._arrival_count += count

    def record_completion(self, batch_size: int, latency_us: int) -> None:
        """Record batch completion. Thread-safe."""
        with self._lock:
            self._completion_count += batch_size
            self._batch_count += 1
            self._last_batch_latency_us = latency_us

    def _read_control_fields(self) -> tuple:
        """Read InfUMA-written control fields (serving_enabled, sample_interval_ms)."""
        if self._mm is None:
            return (0, 0)
        self._mm.seek(0)
        data = self._mm.read(16)
        return struct.unpack(self._CTRL_FMT, data)

    def update(self, pending_count: int) -> None:
        """Flush accumulators to SHM, respecting serving_enabled and sample_interval.

        Should be called periodically from the scheduler loop.
        """
        if self._mm is None:
            return

        enabled, interval_ms = self._read_control_fields()
        if enabled == 0:
            return

        now_us = int(time.monotonic() * 1_000_000)
        if interval_ms > 0 and self._last_write_ts_us > 0:
            elapsed_us = now_us - self._last_write_ts_us
            if elapsed_us < interval_ms * 1000:
                return

        with self._lock:
            arrival = self._arrival_count
            completion = self._completion_count
            batch = self._batch_count
            latency = self._last_batch_latency_us

        # Write data fields at offset 16 (arrival_count..last_update_ts_us)
        self._mm.seek(16)
        self._mm.write(struct.pack(
            self._DATA_FMT,
            arrival,
            completion,
            pending_count,
            batch,
            latency,
            now_us,
        ))
        self._mm.flush()
        self._last_write_ts_us = now_us
