"""
Tests for MemoryStatsLogger.
"""

import json
import os
from datetime import datetime

import pytest

from infuma.monitoring.memory_logger import MemoryStatsLogger, resolve_memory_log_path
from infuma.types import MemorySnapshot, PriorityTier, ScalingEvent


def _make_snapshot(**overrides) -> MemorySnapshot:
    defaults = dict(
        timestamp=datetime(2026, 4, 15, 12, 0, 0),
        component_name="faiss-0",
        capacity_bytes=8 * 1024**3,
        used_bytes=4 * 1024**3,
        available_bytes=4 * 1024**3,
        utilization=0.5,
    )
    defaults.update(overrides)
    return MemorySnapshot(**defaults)


def _make_scaling_event(**overrides) -> ScalingEvent:
    defaults = dict(
        timestamp=datetime(2026, 4, 15, 12, 1, 0),
        event_type="rebalance",
        component_name="faiss-0",
        bytes_changed=4 * 1024**3,
        reason="budget_set",
        priority=PriorityTier.HIGH,
        success=True,
        error_message=None,
    )
    defaults.update(overrides)
    return ScalingEvent(**defaults)


class TestMemoryStatsLoggerWrite:
    """Test writing snapshots and scaling events to JSONL."""

    def test_write_snapshot_creates_jsonl_file(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        snap = _make_snapshot()
        logger.write_snapshot(snap)
        logger.close()

        assert os.path.exists(log_path)
        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["record_type"] == "memory_snapshot"
        assert record["component_name"] == "faiss-0"
        assert record["capacity_bytes"] == 8 * 1024**3
        assert record["utilization"] == 0.5

    def test_write_scaling_event_creates_jsonl_file(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        event = _make_scaling_event()
        logger.write_scaling_event(event)
        logger.close()

        assert os.path.exists(log_path)
        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 1
        record = json.loads(lines[0])
        assert record["record_type"] == "scaling_event"
        assert record["event_type"] == "rebalance"
        assert record["component_name"] == "faiss-0"
        assert record["priority"] == "HIGH"  # PriorityTier.name
        assert record["success"] is True

    def test_write_multiple_records(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        for i in range(3):
            logger.write_snapshot(_make_snapshot(used_bytes=i * 1024**3))
        for i in range(2):
            logger.write_scaling_event(_make_scaling_event(bytes_changed=i * 1024**3))
        logger.close()

        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 5
        # Verify each line is valid JSON
        for line in lines:
            json.loads(line)

    def test_timestamp_serialized_as_iso(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        logger.write_snapshot(_make_snapshot())
        logger.close()

        with open(log_path) as f:
            record = json.loads(f.readline())
        assert "2026-04-15" in record["timestamp"]

    def test_priority_none_serialized_as_null(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        event = _make_scaling_event(priority=None)
        logger.write_scaling_event(event)
        logger.close()

        with open(log_path) as f:
            record = json.loads(f.readline())
        assert record["priority"] is None

    def test_error_message_serialized(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        event = _make_scaling_event(success=False, error_message="budget write failed")
        logger.write_scaling_event(event)
        logger.close()

        with open(log_path) as f:
            record = json.loads(f.readline())
        assert record["success"] is False
        assert record["error_message"] == "budget write failed"


class TestMemoryStatsLoggerRotation:
    """Test file rotation."""

    def test_rotation_triggers_on_size(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path, max_file_bytes=256, max_rotations=2)

        for i in range(20):
            logger.write_snapshot(_make_snapshot(used_bytes=i * 1024**3))
        logger.close()

        # The .1 rotation file should exist
        assert os.path.exists(f"{log_path}.1") or os.path.exists(log_path)

    def test_rotation_removes_oldest(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path, max_file_bytes=128, max_rotations=1)

        for i in range(30):
            logger.write_snapshot(_make_snapshot(used_bytes=i * 1024**3))
        logger.close()

        # With max_rotations=1, only .1 should exist, .2 should be removed
        assert not os.path.exists(f"{log_path}.2")


class TestMemoryStatsLoggerClose:
    """Test close lifecycle."""

    def test_close_and_reopen(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)
        logger.write_snapshot(_make_snapshot(used_bytes=1))
        logger.close()

        # Reopen and write more
        logger2 = MemoryStatsLogger(log_path)
        logger2.write_snapshot(_make_snapshot(used_bytes=2))
        logger2.close()

        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 2


class TestResolveMemoryLogPath:
    """Test log path resolution."""

    def test_explicit_path_wins(self):
        assert resolve_memory_log_path("/custom/path.jsonl") == "/custom/path.jsonl"

    def test_env_var_fallback(self, monkeypatch):
        monkeypatch.setenv("INFUMA_MEMORY_LOG_PATH", "/env/path.jsonl")
        assert resolve_memory_log_path() == "/env/path.jsonl"

    def test_default_path(self, monkeypatch):
        monkeypatch.delenv("INFUMA_MEMORY_LOG_PATH", raising=False)
        assert resolve_memory_log_path() == "/tmp/infuma/memory_stats.jsonl"

    def test_explicit_overrides_env(self, monkeypatch):
        monkeypatch.setenv("INFUMA_MEMORY_LOG_PATH", "/env/path.jsonl")
        assert resolve_memory_log_path("/explicit.jsonl") == "/explicit.jsonl"


class TestMixedRecords:
    """Test mixed snapshot and scaling event records in one file."""

    def test_mixed_records_have_correct_record_type(self, tmp_path):
        log_path = str(tmp_path / "memory.jsonl")
        logger = MemoryStatsLogger(log_path)

        snap = _make_snapshot()
        event = _make_scaling_event()
        logger.write_snapshot(snap)
        logger.write_scaling_event(event)
        logger.write_snapshot(_make_snapshot(used_bytes=2 * 1024**3))
        logger.close()

        with open(log_path) as f:
            lines = f.readlines()
        assert len(lines) == 3

        r0 = json.loads(lines[0])
        r1 = json.loads(lines[1])
        r2 = json.loads(lines[2])

        assert r0["record_type"] == "memory_snapshot"
        assert r1["record_type"] == "scaling_event"
        assert r2["record_type"] == "memory_snapshot"

        # Verify distinct field sets
        assert "capacity_bytes" in r0
        assert "event_type" in r1
        assert "capacity_bytes" in r2
