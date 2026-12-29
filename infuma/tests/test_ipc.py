"""
Tests for IPC backends.
"""

import pytest

from infuma.exceptions import IpcError, IpcProtocolError
from infuma.ipc import CompositeBackend, SharedMemoryBackend, UnixSocketBackend
from infuma.types import (
    CompositeIpcConfig,
    IpcCommand,
    ShmIpcConfig,
    SocketIpcConfig,
    LLMBackendType,
)


class TestSharedMemoryBackend:
    """Test suite for SharedMemoryBackend."""

    def test_backend_creation(self):
        """Test backend can be created."""
        config = ShmIpcConfig(
            device_ids=[0],
            shm_prefix="/infuma_test",
            command_struct_size=32
        )
        backend = SharedMemoryBackend("test-component", config)
        assert backend is not None
        assert backend.component_name == "test-component"
        assert not backend.is_connected

    def test_connect_disconnect(self):
        """Test connect and disconnect."""
        config = ShmIpcConfig(
            device_ids=[0],
            shm_prefix="/infuma_test",
            command_struct_size=32
        )
        backend = SharedMemoryBackend("test-component", config)

        # Connect
        backend.connect()
        assert backend.is_connected

        # Disconnect
        backend.disconnect()
        assert not backend.is_connected

    def test_context_manager(self):
        """Test backend works as context manager."""
        config = ShmIpcConfig(
            device_ids=[0],
            shm_prefix="/infuma_test"
        )

        with SharedMemoryBackend("test-component", config) as backend:
            assert backend.is_connected

        assert not backend.is_connected

    def test_pack_unpack_command(self):
        """Test command packing and unpacking."""
        config = ShmIpcConfig(
            device_ids=[0],
            shm_prefix="/infuma_test",
            command_magic=0x4956464C,
            command_version=1,
            command_struct_size=32,
            command_struct_format="=IIIIqq",
        )
        backend = SharedMemoryBackend("test-component", config)

        # Pack command
        packed = backend._pack_command(
            state=backend.STATE_PENDING,
            opcode=1,   # evict opcode = 1
            list_id=42,
            result=0
        )
        assert len(packed) == 32

        # Unpack command
        unpacked = backend._unpack_command(packed)
        assert unpacked["magic"] == 0x4956464C
        assert unpacked["version"] == 1
        assert unpacked["state"] == backend.STATE_PENDING
        assert unpacked["opcode"] == 1
        assert unpacked["list_id"] == 42

    def test_unpack_invalid_buffer(self):
        """Test unpacking invalid buffer raises error."""
        config = ShmIpcConfig(
            device_ids=[0],
            shm_prefix="/infuma_test"
        )
        backend = SharedMemoryBackend("test-component", config)

        with pytest.raises(IpcProtocolError):
            backend._unpack_command(b"invalid")


class TestUnixSocketBackend:
    """Test suite for UnixSocketBackend."""

    def test_backend_creation(self):
        """Test backend can be created."""
        config = SocketIpcConfig(
            socket_dir="/tmp/infuma_test",
            tp_size=1,
            timeout_ms=1000
        )
        backend = UnixSocketBackend("test-component", config)
        assert backend is not None
        assert not backend.is_connected

    def test_socket_path_generation(self):
        """Test socket path generation."""
        config = SocketIpcConfig(
            socket_dir="/tmp/infuma_test",
            tp_size=1,
            timeout_ms=1000
        )
        backend = UnixSocketBackend("test-component", config)

        path = backend._get_socket_path(0)
        assert "/tmp/infuma_test" in path
        assert path.endswith(".sock")
        assert len(path) <= 108  # Linux limit

    def test_socket_path_too_long(self):
        """Test very long component name raises error."""
        config = SocketIpcConfig(
            socket_dir="/tmp/infuma_test",
            tp_size=1,
            timeout_ms=1000
        )
        backend = UnixSocketBackend("a" * 200, config)

        with pytest.raises(IpcError):
            backend._get_socket_path(0)


class TestCompositeBackend:
    """Test suite for CompositeBackend."""

    def test_backend_creation(self):
        """Test backend can be created."""
        config = CompositeIpcConfig(
            backend=LLMBackendType.SGLANG,
            device_ids=[0],
            tp_size=1,
            socket_dir="/tmp/infuma_test",
            timeout_ms=1000,
            ipc_name="test_SGLang_0"
        )
        backend = CompositeBackend("test-component", config)
        assert backend is not None
        assert not backend.is_connected

    def test_connect_disconnect(self):
        """Test connect and disconnect."""
        config = CompositeIpcConfig(
            backend=LLMBackendType.VLLM,
            device_ids=[0],
            tp_size=1,
            socket_dir="/tmp/infuma_test",
            timeout_ms=1000,
            ipc_name="test_VLLM_0"
        )
        backend = CompositeBackend("test-component", config)

        # Connect
        backend.connect()
        assert backend.is_connected

        # Disconnect
        backend.disconnect()
        assert not backend.is_connected
