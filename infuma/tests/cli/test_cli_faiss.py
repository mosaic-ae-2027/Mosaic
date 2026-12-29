"""
Tests for CLI faiss commands.
"""

import pytest
from typer.testing import CliRunner

from infuma.cli.main import app

runner = CliRunner()


class TestFaissCommands:
    """Test suite for faiss CLI commands."""

    def test_faiss_pool_list(self):
        """Test faiss pool list command."""
        result = runner.invoke(app, ["faiss", "pool-list"])
        assert result.exit_code == 0

    def test_faiss_pool_list_json(self):
        """Test faiss pool list JSON format."""
        result = runner.invoke(app, ["faiss", "pool-list", "--json"])
        assert result.exit_code == 0
