"""
Tests for ServingInfoShmChannel.

Uses temporary files (not /dev/shm) so tests run without root or special permissions.
"""

import mmap
import os
import struct
import tempfile

import pytest

from infuma.ipc.serving_shm import ServingInfoShmChannel
from infuma.types import SERVING_INFO_SHM_SIZE, ServingInfo


@pytest.fixture
def shm_file(tmp_path):
    """Create a 64-byte temp file simulating a ServingInfo SHM segment."""
    path = str(tmp_path / "test_serving_info")
    with open(path, "wb") as f:
        f.write(b"\x00" * SERVING_INFO_SHM_SIZE)
    return path


@pytest.fixture
def channel(shm_file):
    """Create a ServingInfoShmChannel pointing at the temp file."""
    return ServingInfoShmChannel(shm_file)


class TestServingInfoShmChannelOpenClose:
    """Test open/close lifecycle."""

    def test_open_succeeds_when_file_exists(self, channel):
        assert channel.open() is True
        assert channel.is_open() is True

    def test_open_fails_when_file_missing(self, tmp_path):
        ch = ServingInfoShmChannel(str(tmp_path / "nonexistent"))
        assert ch.open() is False
        assert ch.is_open() is False

    def test_open_idempotent(self, channel):
        assert channel.open() is True
        assert channel.open() is True  # second call is a no-op
        assert channel.is_open() is True

    def test_close_after_open(self, channel):
        channel.open()
        channel.close()
        assert channel.is_open() is False

    def test_close_without_open_is_noop(self, shm_file):
        ch = ServingInfoShmChannel(shm_file)
        ch.close()  # should not raise
        assert ch.is_open() is False

    def test_reopen_after_close(self, channel):
        channel.open()
        channel.close()
        assert channel.open() is True
        assert channel.is_open() is True

    def test_shm_path_property(self, shm_file):
        ch = ServingInfoShmChannel(shm_file)
        assert ch.shm_path == shm_file


class TestServingInfoShmChannelRead:
    """Test reading ServingInfo from SHM."""

    def test_read_zeroed_file(self, channel):
        info = channel.read("test-comp")
        assert info.component_name == "test-comp"
        assert info.serving_enabled == 0
        assert info.sample_interval_ms == 0
        assert info.arrival_count == 0
        assert info.completion_count == 0
        assert info.pending_count == 0
        assert info.batch_count == 0
        assert info.last_batch_latency_us == 0
        assert info.last_update_ts_us == 0

    def test_read_nonzero_values(self, channel, shm_file):
        # Write known values directly to the file
        values = (1, 100, 500, 480, 20, 10, 12345, 999999)
        with open(shm_file, "r+b") as f:
            mm = mmap.mmap(f.fileno(), SERVING_INFO_SHM_SIZE)
            mm.seek(0)
            mm.write(struct.pack("=qqqqqqqq", *values))
            mm.close()

        info = channel.read("test-comp")
        assert info.serving_enabled == 1
        assert info.sample_interval_ms == 100
        assert info.arrival_count == 500
        assert info.completion_count == 480
        assert info.pending_count == 20
        assert info.batch_count == 10
        assert info.last_batch_latency_us == 12345
        assert info.last_update_ts_us == 999999

    def test_read_missing_file_returns_default(self, tmp_path):
        ch = ServingInfoShmChannel(str(tmp_path / "nonexistent"))
        info = ch.read("test-comp")
        assert info.component_name == "test-comp"
        assert info.serving_enabled == 0  # all zeros

    def test_read_lazy_opens(self, channel):
        """read() should auto-open the SHM on first call."""
        assert not channel.is_open()
        info = channel.read("test-comp")
        assert channel.is_open()
        assert info.component_name == "test-comp"


class TestServingInfoShmChannelWriteControl:
    """Test writing control fields to SHM."""

    def test_write_control_enables_serving(self, channel, shm_file):
        channel.write_control(enabled=True, sample_interval_ms=50)
        # Read back directly
        with open(shm_file, "rb") as f:
            data = f.read(16)
        enabled_val, interval_val = struct.unpack("=qq", data)
        assert enabled_val == 1
        assert interval_val == 50

    def test_write_control_disables_serving(self, channel, shm_file):
        channel.write_control(enabled=False, sample_interval_ms=0)
        with open(shm_file, "rb") as f:
            data = f.read(16)
        enabled_val, interval_val = struct.unpack("=qq", data)
        assert enabled_val == 0
        assert interval_val == 0

    def test_write_control_preserves_data_fields(self, channel, shm_file):
        # Write data fields directly first
        with open(shm_file, "r+b") as f:
            mm = mmap.mmap(f.fileno(), SERVING_INFO_SHM_SIZE)
            mm.seek(16)
            mm.write(struct.pack("=qqqqqq", 500, 480, 20, 10, 12345, 999999))
            mm.close()

        channel.write_control(enabled=True, sample_interval_ms=100)

        # Verify data fields are intact
        info = channel.read("test-comp")
        assert info.serving_enabled == 1
        assert info.sample_interval_ms == 100
        assert info.arrival_count == 500
        assert info.completion_count == 480

    def test_write_control_missing_file_raises(self, tmp_path):
        ch = ServingInfoShmChannel(str(tmp_path / "nonexistent"))
        with pytest.raises(Exception, match="ServingInfo SHM not found"):
            ch.write_control(enabled=True)

    def test_write_control_lazy_opens(self, channel):
        """write_control() should auto-open the SHM on first call."""
        assert not channel.is_open()
        channel.write_control(enabled=True, sample_interval_ms=0)
        assert channel.is_open()
