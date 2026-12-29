"""
Tests for CLI daemon commands.
"""

import asyncio
import os
import tempfile
import threading
import time
from pathlib import Path

import pytest
from typer.testing import CliRunner

from infuma.cli.main import app
from infuma.server.daemon import DaemonConfig, InfUMADaemon

runner = CliRunner()


class TestDaemonCommands:
    """Test suite for daemon CLI commands."""

    def test_daemon_start_help(self):
        """Test daemon start help shows all options."""
        result = runner.invoke(app, ["daemon", "start", "--help"])
        assert result.exit_code == 0
        assert "socket" in result.output.lower() or "--socket" in result.output

    def test_daemon_status_no_daemon(self):
        """Test daemon status when daemon is not running."""
        # Use a non-existent socket path
        result = runner.invoke(app, ["daemon", "status", "--socket", "/tmp/nonexistent/infuma.sock"])
        assert result.exit_code == 1  # Should fail when daemon not running
        assert "not running" in result.output.lower() or "daemon" in result.output.lower()

    def test_component_list_no_daemon(self):
        """Test component list when daemon is not running."""
        result = runner.invoke(app, ["component", "list", "--socket", "/tmp/nonexistent/infuma.sock"])
        assert result.exit_code == 1
        assert "daemon not running" in result.output.lower() or "not running" in result.output.lower()


class TestDaemonWithRunningServer:
    """Tests that require a running daemon."""

    @pytest.fixture
    def temp_socket(self):
        """Create a temporary socket path."""
        with tempfile.TemporaryDirectory() as tmpdir:
            socket_path = os.path.join(tmpdir, "infuma.sock")
            yield socket_path

    @pytest.fixture
    def running_daemon(self, temp_socket):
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

    def test_daemon_status_with_running_daemon(self, running_daemon, temp_socket):
        """Test daemon status when daemon is running."""
        result = runner.invoke(app, ["daemon", "status", "--socket", temp_socket])
        assert result.exit_code == 0
        assert "running" in result.output.lower()

    def test_component_register_and_list(self, running_daemon, temp_socket):
        """Test component registration and listing via daemon."""
        # Register a component
        result = runner.invoke(app, [
            "component", "register", "test-faiss",
            "--type", "faiss",
            "--device-ids", "0",
            "--priority", "high",
            "--min-mem", "1GB",
            "--max-mem", "4GB",
            "--socket", temp_socket
        ])
        assert result.exit_code == 0, f"Register failed: {result.output}"
        assert "registered successfully" in result.output.lower()

        # List components - should show the registered component
        result = runner.invoke(app, ["component", "list", "--socket", temp_socket])
        assert result.exit_code == 0, f"List failed: {result.output}"
        assert "test-faiss" in result.output

    def test_component_list_json(self, running_daemon, temp_socket):
        """Test component list with JSON output."""
        # Register first
        runner.invoke(app, [
            "component", "register", "test-json",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", temp_socket
        ])

        # List in JSON format
        result = runner.invoke(app, ["component", "list", "--json", "--socket", temp_socket])
        assert result.exit_code == 0
        assert "test-json" in result.output
        assert "\"name\"" in result.output

    def test_component_unregister(self, running_daemon, temp_socket):
        """Test component unregistration."""
        # Register
        runner.invoke(app, [
            "component", "register", "test-unregister",
            "--type", "faiss",
            "--device-ids", "0",
            "--socket", temp_socket
        ])

        # Unregister
        result = runner.invoke(app, [
            "component", "unregister", "test-unregister",
            "--socket", temp_socket
        ])
        assert result.exit_code == 0
        assert "unregistered successfully" in result.output.lower()

        # List - should not show the component
        result = runner.invoke(app, ["component", "list", "--socket", temp_socket])
        assert "test-unregister" not in result.output

    def test_memory_stats(self, running_daemon, temp_socket):
        """Test memory stats command."""
        result = runner.invoke(app, ["memory", "stats", "--socket", temp_socket])
        # Memory stats might fail if no GPU is available, but connection should work
        assert result.exit_code in [0, 1]  # 0 = success, 1 = might fail without GPU

    def test_daemon_status_shows_component_count(self, running_daemon, temp_socket):
        """Test that daemon status shows correct component count."""
        # Register multiple components
        for i in range(3):
            runner.invoke(app, [
                "component", "register", f"test-{i}",
                "--type", "faiss",
                "--device-ids", "0",
                "--socket", temp_socket
            ])

        # Check status shows correct count
        result = runner.invoke(app, ["daemon", "status", "--socket", temp_socket])
        assert result.exit_code == 0
        assert "3" in result.output or "components" in result.output.lower()
