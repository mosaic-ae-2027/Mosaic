"""Cross-process seqlock for asynchronous AMS snapshot publication."""

from __future__ import annotations

import mmap
import os
import struct
import threading
from pathlib import Path


_MASK = (1 << 64) - 1
_SIZE = 16


class SemanticGenerationBeaconError(RuntimeError):
    pass


class SemanticGenerationBeaconWriter:
    def __init__(self, path: Path) -> None:
        self.path = Path(path).resolve()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._fd = os.open(self.path, os.O_CREAT | os.O_RDWR, 0o600)
        os.ftruncate(self._fd, _SIZE)
        self._mapping = mmap.mmap(self._fd, _SIZE, access=mmap.ACCESS_WRITE)
        self._lock = threading.Lock()
        self._closed = False

    def write(self, generation: int) -> None:
        if not isinstance(generation, int) or isinstance(generation, bool) or generation < 0:
            raise SemanticGenerationBeaconError(
                "semantic generation must be a nonnegative integer"
            )
        if generation > _MASK:
            raise SemanticGenerationBeaconError("semantic generation overflow")
        payload = struct.pack(">QQ", generation, generation ^ _MASK)
        with self._lock:
            if self._closed:
                raise SemanticGenerationBeaconError("generation beacon is closed")
            self._mapping.seek(0)
            self._mapping.write(payload)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._mapping.close()
            os.close(self._fd)


def read_semantic_generation(path: Path, *, attempts: int = 8) -> int | None:
    """Read a self-validating generation, retrying a concurrent torn read."""

    resolved = Path(path).resolve()
    for _ in range(max(1, attempts)):
        try:
            fd = os.open(resolved, os.O_RDONLY)
        except FileNotFoundError:
            return None
        try:
            payload = os.pread(fd, _SIZE, 0)
        finally:
            os.close(fd)
        if len(payload) != _SIZE:
            continue
        generation, complement = struct.unpack(">QQ", payload)
        if complement == generation ^ _MASK:
            return generation
    raise SemanticGenerationBeaconError(
        "could not read a self-consistent semantic generation beacon"
    )
