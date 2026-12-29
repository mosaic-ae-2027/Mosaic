"""
IPC abstraction layer for InfUMA Manager.

Provides pluggable IPC backends for different communication mechanisms:
- SharedMemoryBackend: POSIX shared memory (faiss-style)
- UnixSocketBackend: Unix domain sockets (kvcached-style)
- CompositeBackend: Combination of multiple mechanisms
- ServingInfoShmChannel: 64-byte ServingInfo SHM read/write
"""

from .base import IpcBackend
from .serving_shm import ServingInfoShmChannel
from .shm import SharedMemoryBackend
from .socket import UnixSocketBackend
from .composite import CompositeBackend

__all__ = [
    "IpcBackend",
    "ServingInfoShmChannel",
    "SharedMemoryBackend",
    "UnixSocketBackend",
    "CompositeBackend",
]
