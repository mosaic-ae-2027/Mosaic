"""Minimal POSIX-SHM segments for InfUMA control of the embedder.

Two segments per device, both SELF-CREATED by the embedder (it owns them, like
the Faiss ServingInfo writer), with layouts byte-identical to InfUMA's contracts
so InfUMA's stock readers/writers work unchanged:

  /dev/shm/embedder_meminfo_{dev}        40 B  (MOCI MemInfo + budget domain)
      total_size    @0   int64  <- WRITTEN BY INFUMA (requested byte budget)
      used_size     @8   int64  <- written by embedder (footprint: R or O)
      prealloc_size @16  int64  <- written by embedder (=0; no pool)
      domain_min_size @24 int64 <- written once by embedder (offloaded O)
      domain_max_size @32 int64 <- written once by embedder (resident R)

  /dev/shm/embedder_serving_info_{dev}   64 B  (infuma SERVING_INFO_FIELDS)
      serving_enabled     @0   int64  <- InfUMA (control)
      sample_interval_ms  @8   int64  <- InfUMA (control)
      arrival_count       @16  int64  <- embedder (data)
      completion_count    @24  int64  <- embedder
      pending_count       @32  int64  <- embedder
      batch_count         @40  int64  <- embedder
      last_batch_latency_us @48 int64 <- embedder
      last_update_ts_us   @56  int64  <- embedder

Deliberately MINIMAL: the embedder is a whole-unit BINARY component (resident R
or offloaded O), so it needs NO 312-byte ShmControlBlock — convergence is
observed by InfUMA via ``used_size`` (kvcached-style async). Field-level single
-writer ownership (InfUMA writes total_size + serving control; embedder writes
the rest) means 8-byte-aligned int64 writes on x86-64 need no lock.
"""

import logging
import mmap
import os
import struct

logger = logging.getLogger("embedder_offload.shm")

# --- MemInfo (portable 24 B prefix + component-private domain extension) ---
MEMINFO_SIZE = 40
_OFF_TOTAL = 0
_OFF_USED = 8
_OFF_PREALLOC = 16
_OFF_DOMAIN_MIN = 24
_OFF_DOMAIN_MAX = 32

# --- ServingInfo (must equal infuma SERVING_INFO_FIELDS: 8 x int64, 64 B) ---
SERVING_SIZE = 64
_OFF_SERVING_ENABLED = 0
_OFF_SAMPLE_INTERVAL = 8
_OFF_ARRIVAL = 16
_OFF_COMPLETION = 24
_OFF_PENDING = 32
_OFF_BATCH = 40
_OFF_LAST_LATENCY = 48
_OFF_LAST_TS = 56

_MEMINFO_NAME = "embedder_meminfo_{dev}"
_SERVING_NAME = "embedder_serving_info_{dev}"


def _shm_path(name: str) -> str:
    return f"/dev/shm/{name}"


def _create_zeroed(path: str, size: int) -> "mmap.mmap":
    """Create (or truncate) a /dev/shm segment of exactly ``size`` bytes, zeroed."""
    fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        os.ftruncate(fd, size)
        mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
    finally:
        os.close(fd)  # mmap keeps the mapping alive after the fd is closed
    mm.seek(0)
    mm.write(b"\x00" * size)
    mm.flush()
    return mm


def _write_i64(mm: "mmap.mmap", offset: int, value: int) -> None:
    mm.seek(offset)
    mm.write(struct.pack("=q", int(value)))


def _read_i64(mm: "mmap.mmap", offset: int) -> int:
    mm.seek(offset)
    return struct.unpack("=q", mm.read(8))[0]


class EmbedderShm:
    """Owns (creates + writes) the embedder's MemInfo + ServingInfo SHM segments.

    The InfUMA-side EmbedderConnector opens these existing segments read/write
    (never creates or unlinks them).
    """

    def __init__(self, device_id: int, resident_bytes: int, offloaded_bytes: int):
        self.device_id = int(device_id)
        self.meminfo_name = _MEMINFO_NAME.format(dev=self.device_id)
        self.serving_name = _SERVING_NAME.format(dev=self.device_id)
        self._resident_bytes = int(resident_bytes)
        self._offloaded_bytes = int(offloaded_bytes)
        if not 0 <= self._offloaded_bytes <= self._resident_bytes:
            raise ValueError("embedder budget domain requires 0 <= O <= R")
        self._mem = None
        self._serv = None

    def create(self) -> None:
        """Self-create both segments before InfUMA connects. Idempotent."""
        self._mem = _create_zeroed(_shm_path(self.meminfo_name), MEMINFO_SIZE)
        self._serv = _create_zeroed(_shm_path(self.serving_name), SERVING_SIZE)
        # Start resident: budget=R, footprint=R. InfUMA may later lower total_size.
        _write_i64(self._mem, _OFF_TOTAL, self._resident_bytes)
        _write_i64(self._mem, _OFF_USED, self._resident_bytes)
        _write_i64(self._mem, _OFF_PREALLOC, 0)
        _write_i64(self._mem, _OFF_DOMAIN_MIN, self._offloaded_bytes)
        _write_i64(self._mem, _OFF_DOMAIN_MAX, self._resident_bytes)
        self._mem.flush()
        logger.info(
            "embedder_offload: created SHM %s (40B) + %s (64B), resident=%d B",
            self.meminfo_name, self.serving_name, self._resident_bytes,
        )

    # ---- MemInfo ----
    def read_budget(self) -> int:
        """Read InfUMA-written total_size (the requested byte budget)."""
        return _read_i64(self._mem, _OFF_TOTAL)

    def publish_usage(self, used_bytes: int, prealloc_bytes: int = 0) -> None:
        _write_i64(self._mem, _OFF_USED, used_bytes)
        _write_i64(self._mem, _OFF_PREALLOC, prealloc_bytes)
        self._mem.flush()

    # ---- ServingInfo ----
    def serving_enabled(self) -> bool:
        return _read_i64(self._serv, _OFF_SERVING_ENABLED) != 0

    def publish_serving(self, arrival, completion, pending, batch,
                        last_latency_us, ts_us) -> None:
        _write_i64(self._serv, _OFF_ARRIVAL, arrival)
        _write_i64(self._serv, _OFF_COMPLETION, completion)
        _write_i64(self._serv, _OFF_PENDING, pending)
        _write_i64(self._serv, _OFF_BATCH, batch)
        _write_i64(self._serv, _OFF_LAST_LATENCY, last_latency_us)
        _write_i64(self._serv, _OFF_LAST_TS, ts_us)  # written LAST (freshness marker)
        self._serv.flush()

    def close(self, unlink: bool = True) -> None:
        for mm in (self._mem, self._serv):
            if mm is not None:
                try:
                    mm.close()
                except Exception:
                    pass
        self._mem = self._serv = None
        if unlink:
            for name in (self.meminfo_name, self.serving_name):
                try:
                    os.unlink(_shm_path(name))
                except FileNotFoundError:
                    pass
                except Exception:
                    logger.debug("embedder_offload: unlink %s failed", name, exc_info=True)
