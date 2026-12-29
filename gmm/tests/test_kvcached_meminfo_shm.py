"""
24-byte MemInfo SHM: same layout as kvcached MemInfoStruct; GMM must open and read it.
"""

import ctypes
import os
import struct
import uuid

import mmap

from gmm.connectors.kvcached_connector import (
    KVCACHED_MEMINFO_STATE_LAYOUT,
    KVCachedConnector,
)
from gmm.ipc import SharedMemoryBackend
from gmm.types import (
    ComponentType,
    CompositeIpcConfig,
    LLMBackendType,
    MemoryConfig,
    ShmIpcConfig,
)


def _libc() -> ctypes.CDLL:
    return ctypes.CDLL("libc.so.6", use_errno=True)


def _create_posix_meminfo_shm(abs_name: str, total: int, used: int, prealloc: int) -> None:
    """Create a POSIX SHM object (leading /) of 24 bytes: three int64 little-endian."""
    libc = _libc()
    shm_open = libc.shm_open
    shm_open.argtypes = [ctypes.c_char_p, ctypes.c_int, ctypes.c_int]
    shm_open.restype = ctypes.c_int
    ftruncate = libc.ftruncate
    ftruncate.argtypes = [ctypes.c_int, ctypes.c_long]
    ftruncate.restype = ctypes.c_int

    flags = os.O_CREAT | os.O_RDWR | os.O_EXCL
    fd = shm_open(abs_name.encode("utf-8"), flags, 0o666)
    if fd < 0:
        errno = ctypes.get_errno()
        raise OSError(errno, os.strerror(errno), abs_name)
    try:
        if ftruncate(fd, 24) != 0:
            errno = ctypes.get_errno()
            raise OSError(errno, os.strerror(errno), abs_name)
        mm = mmap.mmap(fd, 24, mmap.MAP_SHARED, mmap.PROT_WRITE)
        try:
            mm.write(struct.pack("qqq", total, used, prealloc))
            mm.flush()
        finally:
            mm.close()
    finally:
        os.close(fd)


def _shm_unlink(abs_name: str) -> None:
    libc = _libc()
    fn = libc.shm_unlink
    fn.argtypes = [ctypes.c_char_p]
    fn.restype = ctypes.c_int
    fn(abs_name.encode("utf-8"))


def test_kvcached_style_meminfo_shm_readable():
    """SharedMemoryBackend with KVCached-style config reads 24-byte MemInfo segment."""
    token = uuid.uuid4().hex[:12]
    abs_name = f"/gmm_ut_kv_meminfo_{token}"
    total_b = 40 * 1024**3
    used_b = 1_234_567_890
    prealloc_b = 999_888

    _create_posix_meminfo_shm(abs_name, total_b, used_b, prealloc_b)

    config = ShmIpcConfig(
        shm_prefix=abs_name,
        device_ids=[],
        state_layout=KVCACHED_MEMINFO_STATE_LAYOUT,
        state_shm_suffix="",
        state_shm_readonly=True,
        command_struct_size=32,
        opcode_map={},
    )
    backend = SharedMemoryBackend("ut-kvcached-meminfo", config)
    try:
        backend.connect()
        stats = backend.get_memory_stats()
        assert stats.total_bytes == total_b
        assert stats.used_bytes == used_b
        assert stats.available_bytes == total_b - used_b
    finally:
        backend.disconnect()
        try:
            _shm_unlink(abs_name)
        except OSError:
            pass


def test_kvcached_set_budget_via_shm_write():
    """set_mem_info_field writes total_size to the 24-byte MemInfo SHM (budget resize path)."""
    token = uuid.uuid4().hex[:12]
    abs_name = f"/gmm_ut_kv_budget_{token}"
    original_total = 40 * 1024**3
    used_b = 1_000_000_000
    prealloc_b = 500_000

    _create_posix_meminfo_shm(abs_name, original_total, used_b, prealloc_b)

    config = ShmIpcConfig(
        shm_prefix=abs_name,
        device_ids=[],
        state_layout=KVCACHED_MEMINFO_STATE_LAYOUT,
        state_shm_suffix="",
        state_shm_readonly=False,
        command_struct_size=32,
        opcode_map={},
    )
    backend = SharedMemoryBackend("ut-kvcached-budget", config)
    try:
        backend.connect()
        assert not backend._state_readonly, "Backend must open in RW mode"

        stats_before = backend.get_memory_stats()
        assert stats_before.total_bytes == original_total

        new_total = 10 * 1024**3
        backend.set_mem_info_field("total_size", new_total)

        stats_after = backend.get_memory_stats()
        assert stats_after.total_bytes == new_total
        assert stats_after.used_bytes == used_b
    finally:
        backend.disconnect()
        try:
            _shm_unlink(abs_name)
        except OSError:
            pass


def test_kvcached_connector_publishes_cmm_lowered_byte_quantum():
    quantum = 256 * 1024**2
    connector = KVCachedConnector(
        "execution-state",
        ComponentType.KVCACHED,
        MemoryConfig(
            min_guarantee=quantum,
            max_limit=8 * quantum,
        ),
        CompositeIpcConfig(
            backend=LLMBackendType.SGLANG,
            device_ids=[0],
            tp_size=1,
            ipc_name="unused-unit-test-ipc",
            budget_quantum_bytes=quantum,
        ),
    )

    domain = connector.get_budget_domain()
    assert domain.minimum_bytes == quantum
    assert domain.maximum_bytes == 8 * quantum
    assert domain.quantum_bytes == quantum
    assert domain.contains(4 * quantum)
    assert not domain.contains(quantum + 1)
