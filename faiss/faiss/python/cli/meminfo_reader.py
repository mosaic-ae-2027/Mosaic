# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the MIT license found in the
# LICENSE file in the root directory of this source tree.

"""MemInfo SHM reader for faissctl.

Reads ``/dev/shm/faiss_gpu_pool_meminfo_{dev}`` following the
``FAISS_MEM_INFO_FIELDS`` contract (56 B = base 24 B + Faiss-specific
extension fields).

Stays backward compatible with the 24 B ``MEM_INFO_FIELDS`` legacy layout:
when the SHM file is 24 B we still return the first three fields and set
extension fields to ``None``.

Usage::

    reader = MemInfoReader(device_id=0)
    snap = reader.read()
    if snap is not None:
        print(snap.total_size, snap.upper_bound_size)
    reader.close()
"""

from __future__ import annotations

import glob
import os
import struct
from dataclasses import dataclass
from typing import List, Optional


# Layout contract mirrors infuma/types.py FAISS_MEM_INFO_FIELDS (single
# source of truth lives there; this constant is a local copy for the CLI
# so faissctl doesn't depend on infuma being installed).
_BASE_SHM_SIZE = 24   # MEM_INFO_FIELDS: total + used + prealloc
_FAISS_MUB_SHM_SIZE = 32  # + upper_bound_size (offset 24, int64)
_FAISS_SHM_SIZE = 56      # + fixed/pinned/utilization_hint (offsets 32/40/48)

_SHM_DIR = "/dev/shm"
_SHM_PREFIX = "faiss_gpu_pool_meminfo_"


@dataclass(frozen=True)
class MemInfoSnapshot:
    """Immutable point-in-time view of a MemInfo SHM segment."""

    device_id: int
    total_size: int
    used_size: int
    prealloc_size: int
    # None when the SHM is the 24 B legacy layout (no MUB published yet).
    upper_bound_size: Optional[int]
    fixed_size: Optional[int] = None
    pinned_size: Optional[int] = None
    utilization_hint: Optional[int] = None

    @property
    def has_mub(self) -> bool:
        return self.upper_bound_size is not None

    def room_to_expand(self) -> Optional[int]:
        """MUB − total_size, or ``None`` when MUB is unavailable.

        A positive number means further ``pool expand`` requests can still
        gain budget; zero or negative means the pool is already at or
        beyond the C++-enforced ceiling and requests will be clamped.
        """
        if self.upper_bound_size is None:
            return None
        return max(0, int(self.upper_bound_size) - int(self.total_size))


class MemInfoReader:
    """Lazy attacher for the MemInfo SHM segment on a single device.

    Safe to instantiate when the SHM doesn't exist — ``read()`` simply
    returns ``None``. Same for permission errors or size mismatches.
    """

    def __init__(self, device_id: int):
        self._device_id = int(device_id)
        self._path = os.path.join(_SHM_DIR, f"{_SHM_PREFIX}{self._device_id}")
        self._fd: Optional[int] = None
        self._size: int = 0

    def _attach(self) -> bool:
        if self._fd is not None:
            return True
        try:
            st = os.stat(self._path)
        except OSError:
            return False
        if st.st_size not in (_BASE_SHM_SIZE, _FAISS_MUB_SHM_SIZE, _FAISS_SHM_SIZE):
            # Unknown layout; refuse to interpret rather than returning garbage.
            return False
        try:
            self._fd = os.open(self._path, os.O_RDONLY)
        except OSError:
            self._fd = None
            return False
        self._size = int(st.st_size)
        return True

    def read(self) -> Optional[MemInfoSnapshot]:
        """Return the current MemInfo fields, or ``None`` on any failure.

        Re-reads the file on every call — cheap (<=56 B pread from tmpfs).
        """
        if not self._attach():
            return None
        assert self._fd is not None
        try:
            raw = os.pread(self._fd, self._size, 0)
        except OSError:
            return None
        if len(raw) < _BASE_SHM_SIZE:
            return None
        # Three int64 at the base layout; optional fourth int64 for MUB.
        total, used, prealloc = struct.unpack_from("=qqq", raw, 0)
        mub: Optional[int] = None
        fixed: Optional[int] = None
        pinned: Optional[int] = None
        utilization_hint: Optional[int] = None
        if self._size >= _FAISS_MUB_SHM_SIZE:
            (mub_raw,) = struct.unpack_from("=q", raw, _BASE_SHM_SIZE)
            # A negative / zero value means the engine hasn't published MUB
            # yet (e.g. very early in startup). Treat as unavailable.
            mub = int(mub_raw) if mub_raw > 0 else None
        if self._size >= _FAISS_SHM_SIZE:
            fixed, pinned, utilization_hint = struct.unpack_from("=qqq", raw, 32)
            fixed = max(0, int(fixed))
            pinned = max(0, int(pinned))
            utilization_hint = max(0, int(utilization_hint))
        return MemInfoSnapshot(
            device_id=self._device_id,
            total_size=int(total),
            used_size=int(used),
            prealloc_size=int(prealloc),
            upper_bound_size=mub,
            fixed_size=fixed,
            pinned_size=pinned,
            utilization_hint=utilization_hint,
        )

    def close(self) -> None:
        if self._fd is not None:
            try:
                os.close(self._fd)
            except OSError:
                pass
            self._fd = None


def detect_meminfo_devices() -> List[int]:
    """List device IDs that currently have a MemInfo SHM segment.

    Mirrors the pattern of ``pool_commands.detect_gpu_pools`` but uses the
    MemInfo prefix. Returned list is sorted numerically (unlike a raw
    ``sorted(glob)`` which would put device 10 before device 2).
    """
    out: List[int] = []
    for path in glob.glob(os.path.join(_SHM_DIR, f"{_SHM_PREFIX}*")):
        tail = path.rsplit("_", 1)[-1]
        try:
            out.append(int(tail))
        except ValueError:
            continue
    out.sort()
    return out


def read_meminfo(device_id: int) -> Optional[MemInfoSnapshot]:
    """One-shot convenience: attach, read, close."""
    r = MemInfoReader(device_id)
    try:
        return r.read()
    finally:
        r.close()
