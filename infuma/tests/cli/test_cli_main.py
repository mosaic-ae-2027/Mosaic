"""
Tests for CLI main module.
"""

import pytest
from typer.testing import CliRunner

from infuma.cli.main import app

runner = CliRunner()


class TestCLIMain:
    """Test suite for CLI main module."""

    def test_help(self):
        """Test help command."""
        result = runner.invoke(app, ["--help"])
        assert result.exit_code == 0
        assert "InfUMA" in result.output

    def test_component_help(self):
        """Test component subcommand help."""
        result = runner.invoke(app, ["component", "--help"])
        assert result.exit_code == 0
        assert "Component management" in result.output

    def test_memory_help(self):
        """Test memory subcommand help."""
        result = runner.invoke(app, ["memory", "--help"])
        assert result.exit_code == 0
        assert "Memory management" in result.output

    def test_policy_help(self):
        """Test policy subcommand help."""
        result = runner.invoke(app, ["policy", "--help"])
        assert result.exit_code == 0
        assert "Policy management" in result.output

    def test_daemon_help(self):
        """Test daemon subcommand help."""
        result = runner.invoke(app, ["daemon", "--help"])
        assert result.exit_code == 0
        assert "Daemon mode" in result.output
