"""
Tests for CLI component commands.

Note: These tests require a running daemon. Use the fixtures from test_cli_daemon.py
or start the daemon manually before running.
"""

import os
import tempfile
import time

import pytest
from typer.testing import CliRunner

from infuma.cli.main import app
from infuma.server.daemon import DaemonConfig, InfUMADaemon

runner = CliRunner()


@pytest.fixture
def temp_socket_path():
    """Create a temporary socket path for testing."""
    with tempfile.TemporaryDirectory() as tmpdir:
        yield os.path.join(tmpdir, "infuma.sock")


@pytest.fixture
def daemon_process(temp_socket_path):
    """Start a daemon process for testing."""
    import threading
    import asyncio

    config = DaemonConfig(
        unix_socket_path=temp_socket_path,
        enable_unix_socket=True,
        enable_http=False
    )
    daemon = InfUMADaemon(config)

    # Start in background thread
    thread = threading.Thread(
        target=lambda: asyncio.run(daemon.start()),
        daemon=True
    )
    thread.start()

    # Wait for socket creation
    timeout = 5.0
    start = time.time()
    while not os.path.exists(temp_socket_path) and time.time() - start < timeout:
        time.sleep(0.1)

    if not os.path.exists(temp_socket_path):
        raise RuntimeError("Daemon failed to start")

    yield temp_socket_path

    # Cleanup
    try:
        asyncio.run(daemon.stop())
    except Exception:
        pass


class TestComponentCommands:
    """Test suite for component CLI commands with daemon."""

    def test_component_list_no_daemon(self, temp_socket_path):
        """Test listing components when daemon is not running."""
        result = runner.invoke(app, ["component", "list", "--socket", temp_socket_path])
        assert result.exit_code == 1
        assert "daemon not running" in result.output.lower() or "not running" in result.output.lower()

    def test_component_register_success(self, daemon_process):
        """Test successful component registration."""
        result = runner.invoke(app, [
            "component", "register", "test-component",
            "--type", "faiss",
            "--device-ids", "0",
            "--priority", "high",
            "--min-mem", "1GB",
            "--max-mem", "4GB",
            "--socket", daemon_process
        ])
        assert result.exit_code == 0
        assert "registered successfully" in result.output.lower()

    def test_component_list_after_register(self, daemon_process):
        """Test listing components after registration."""
        # Register first
        runner.invoke(app, [
            "component", "register", "list-test",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", daemon_process
        ])

        # List
        result = runner.invoke(app, ["component", "list", "--socket", daemon_process])
        assert result.exit_code == 0
        assert "list-test" in result.output

    def test_component_list_empty(self, daemon_process):
        """Test listing components when none are registered."""
        result = runner.invoke(app, ["component", "list", "--socket", daemon_process])
        assert result.exit_code == 0
        assert "no components" in result.output.lower() or "registered" in result.output.lower()

    def test_component_list_json(self, daemon_process):
        """Test listing components in JSON format."""
        # Register first
        runner.invoke(app, [
            "component", "register", "json-test",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", daemon_process
        ])

        result = runner.invoke(app, ["component", "list", "--json", "--socket", daemon_process])
        assert result.exit_code == 0
        assert "\"name\"" in result.output
        assert "json-test" in result.output

    def test_component_status(self, daemon_process):
        """Test status of registered component."""
        # Register first
        runner.invoke(app, [
            "component", "register", "status-test",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", daemon_process
        ])

        result = runner.invoke(app, ["component", "status", "status-test", "--socket", daemon_process])
        assert result.exit_code == 0
        assert "status-test" in result.output

    def test_component_status_nonexistent(self, daemon_process):
        """Test status of non-existent component."""
        result = runner.invoke(app, ["component", "status", "nonexistent", "--socket", daemon_process])
        assert result.exit_code == 1  # Should fail

    def test_component_unregister(self, daemon_process):
        """Test unregistering a component."""
        # Register first
        runner.invoke(app, [
            "component", "register", "unregister-test",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", daemon_process
        ])

        # Unregister
        result = runner.invoke(app, [
            "component", "unregister", "unregister-test",
            "--socket", daemon_process
        ])
        assert result.exit_code == 0
        assert "unregistered successfully" in result.output.lower()

    def test_component_unregister_nonexistent(self, daemon_process):
        """Test unregistering non-existent component."""
        result = runner.invoke(app, [
            "component", "unregister", "nonexistent",
            "--socket", daemon_process
        ])
        assert result.exit_code == 1  # Should fail

    def test_component_register_invalid_type(self, daemon_process):
        """Test registration with invalid component type."""
        result = runner.invoke(app, [
            "component", "register", "test",
            "--type", "invalid_type",
            "--socket", daemon_process
        ])
        assert result.exit_code == 1
        assert "invalid" in result.output.lower()

    def test_component_register_invalid_priority(self, daemon_process):
        """Test registration with invalid priority."""
        result = runner.invoke(app, [
            "component", "register", "test",
            "--type", "faiss",
            "--priority", "invalid_priority",
            "--socket", daemon_process
        ])
        assert result.exit_code == 1
        assert "invalid" in result.output.lower()

    def test_component_filter_by_type(self, daemon_process):
        """Test filtering components by type."""
        # Register components of different types
        runner.invoke(app, [
            "component", "register", "faiss-1",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", daemon_process
        ])

        # Filter by type
        result = runner.invoke(app, [
            "component", "list", "--filter", "faiss",
            "--socket", daemon_process
        ])
        assert result.exit_code == 0
        assert "faiss-1" in result.output
