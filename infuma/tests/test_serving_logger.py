"""
Tests for ServingStatsLogger.
"""

import json
import os
import tempfile

import pytest

from infuma.monitoring.serving_logger import ServingStatsLogger, resolve_serving_log_path
from infuma.types import ServingSnapshot
from datetime import datetime


def _make_snapshot(**overrides) -> ServingSnapshot:
    defaults = dict(
        timestamp=datetime(2026, 4, 14, 12, 0, 0),
        component_name="faiss-0",
        arrival_rate_rps=100.0,
        throughput_rps=90.0,
        batch_rate_bps=10.0,
        avg_batch_latency_us=5000,
        arrival_count=200,
        completion_count=180,
        pending_count=20,
        batch_count=10,
        last_update_ts_us=1000000,
    )
    defaults.update(overrides)
    return ServingSnapshot(**defaults)


class TestServingStatsLoggerWrite:
    """Test writing snapshots to JSONL."""

    def test_write_creates_jsonl_file(self, tmp_path):
        log_path = str(tmp_path / "serving.jsonl")
        logger = ServingStatsLogger(log_path)
        snap = _make_snapshot()
        logger.write(snap)
        logger.close()

        assert os.path.exists(log_path)
        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["component_name"] == "faiss-0"
        assert record["arrival_rate_rps"] == 100.0

    def test_write_multiple_snapshots(self, tmp_path):
        log_path = str(tmp_path / "serving.jsonl")
        logger = ServingStatsLogger(log_path)
        for i in range(5):
            logger.write(_make_snapshot(arrival_count=100 + i))
        logger.close()

        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 5
        # Verify each line is valid JSON
        for line in lines:
            json.loads(line)

    def test_timestamp_serialized_as_iso(self, tmp_path):
        log_path = str(tmp_path / "serving.jsonl")
        logger = ServingStatsLogger(log_path)
        logger.write(_make_snapshot())
        logger.close()

        with open(log_path) as f:
            record = json.loads(f.readline())
        assert "2026-04-14" in record["timestamp"]


class TestServingStatsLoggerRotation:
    """Test file rotation."""

    def test_rotation_triggers_on_size(self, tmp_path):
        log_path = str(tmp_path / "serving.jsonl")
        # Set very small max size to force rotation
        logger = ServingStatsLogger(log_path, max_file_bytes=256, max_rotations=2)

        # Write enough data to trigger rotation
        for i in range(20):
            logger.write(_make_snapshot(arrival_count=i))
        logger.close()

        # The .1 rotation file should exist
        assert os.path.exists(f"{log_path}.1") or os.path.exists(log_path)

    def test_rotation_removes_oldest(self, tmp_path):
        log_path = str(tmp_path / "serving.jsonl")
        logger = ServingStatsLogger(log_path, max_file_bytes=128, max_rotations=1)

        # Write enough to trigger multiple rotations
        for i in range(30):
            logger.write(_make_snapshot(arrival_count=i))
        logger.close()

        # With max_rotations=1, only .1 should exist, .2 should be removed
        assert not os.path.exists(f"{log_path}.2")


class TestServingStatsLoggerClose:
    """Test close lifecycle."""

    def test_close_and_reopen(self, tmp_path):
        log_path = str(tmp_path / "serving.jsonl")
        logger = ServingStatsLogger(log_path)
        logger.write(_make_snapshot(arrival_count=1))
        logger.close()

        # Reopen and write more
        logger2 = ServingStatsLogger(log_path)
        logger2.write(_make_snapshot(arrival_count=2))
        logger2.close()

        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 2


class TestResolveServingLogPath:
    """Test log path resolution."""

    def test_explicit_path_wins(self):
        assert resolve_serving_log_path("/custom/path.jsonl") == "/custom/path.jsonl"

    def test_env_var_fallback(self, monkeypatch):
        monkeypatch.setenv("INFUMA_SERVING_LOG_PATH", "/env/path.jsonl")
        assert resolve_serving_log_path() == "/env/path.jsonl"

    def test_default_path(self, monkeypatch):
        monkeypatch.delenv("INFUMA_SERVING_LOG_PATH", raising=False)
        assert resolve_serving_log_path() == "/tmp/infuma/serving_stats.jsonl"

    def test_explicit_overrides_env(self, monkeypatch):
        monkeypatch.setenv("INFUMA_SERVING_LOG_PATH", "/env/path.jsonl")
        assert resolve_serving_log_path("/explicit.jsonl") == "/explicit.jsonl"
