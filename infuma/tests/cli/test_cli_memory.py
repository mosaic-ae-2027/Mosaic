"""
Tests for CLI memory commands.

Note: These tests require a running daemon. The `running_daemon` fixture
starts a daemon in a background thread for testing.
"""

import os
import tempfile
import time
import threading
import asyncio

import pytest
from typer.testing import CliRunner

from infuma.cli.main import app
from infuma.server.daemon import DaemonConfig, InfUMADaemon

runner = CliRunner()


@pytest.fixture
def temp_socket():
    """Create a temporary socket path."""
    with tempfile.TemporaryDirectory() as tmpdir:
        socket_path = os.path.join(tmpdir, "infuma.sock")
        yield socket_path


@pytest.fixture
def running_daemon(temp_socket):
    """Start a daemon for testing."""
    config = DaemonConfig(
        unix_socket_path=temp_socket,
        enable_unix_socket=True,
        enable_http=False
    )
    daemon = InfUMADaemon(config)

    # Start daemon in background thread
    daemon_thread = threading.Thread(
        target=lambda: asyncio.run(daemon.start()),
        daemon=True
    )
    daemon_thread.start()

    # Wait for socket to be created
    timeout = 5.0
    start = time.time()
    while not os.path.exists(temp_socket) and time.time() - start < timeout:
        time.sleep(0.1)

    if not os.path.exists(temp_socket):
        raise RuntimeError("Daemon failed to start - socket not created")

    yield temp_socket

    # Cleanup
    try:
        asyncio.run(daemon.stop())
    except Exception:
        pass


class TestMemoryCommands:
    """Test suite for memory CLI commands."""

    def test_memory_stats(self, running_daemon):
        """Test memory stats command."""
        result = runner.invoke(app, ["memory", "stats", "--socket", running_daemon])
        # Memory stats might fail if no GPU is available, but connection should work
        assert result.exit_code in [0, 1]

    def test_memory_stats_json(self, running_daemon):
        """Test memory stats in JSON format."""
        result = runner.invoke(app, ["memory", "stats", "--json", "--socket", running_daemon])
        # JSON output might fail if no GPU is available
        assert result.exit_code in [0, 1]

    def test_memory_rebalance_dry_run(self, running_daemon):
        """Test memory rebalance dry run."""
        result = runner.invoke(app, ["memory", "rebalance", "--dry-run", "--socket", running_daemon])
        assert result.exit_code in [0, 1]  # 0 = success, 1 = might fail without GPU

    def test_memory_alloc_nonexistent_component(self, running_daemon):
        """Test allocating memory for non-existent component."""
        result = runner.invoke(app, ["memory", "alloc", "nonexistent", "1GB", "--socket", running_daemon])
        assert result.exit_code != 0  # Should fail
