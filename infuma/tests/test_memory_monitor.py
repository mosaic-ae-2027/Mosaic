"""
Tests for ResourceMonitor MemoryStatsLogger integration.
"""

from datetime import datetime
from unittest.mock import MagicMock

import pytest

from infuma.monitoring.resource_monitor import ResourceMonitor
from infuma.types import MemoryInfo, MemorySnapshot, PriorityTier, ScalingEvent


def _make_memory_info(total=8 * 1024**3, used=4 * 1024**3, prealloc=0) -> MemoryInfo:
    return MemoryInfo(total_bytes=total, used_bytes=used, prealloc_bytes=prealloc)


class TestMemoryLoggerSetter:
    """Test set/get memory logger."""

    def test_set_and_get_memory_logger(self):
        monitor = ResourceMonitor()
        mock_logger = MagicMock()
        monitor.set_memory_logger(mock_logger)
        assert monitor.get_memory_logger() is mock_logger

    def test_set_none_disables_logger(self):
        monitor = ResourceMonitor()
        mock_logger = MagicMock()
        monitor.set_memory_logger(mock_logger)
        monitor.set_memory_logger(None)
        assert monitor.get_memory_logger() is None


class TestRecordMemoryStatsWithLogger:
    """Test record_memory_stats with logger integration."""

    def test_logger_write_snapshot_called(self):
        monitor = ResourceMonitor()
        info = _make_memory_info()
        monitor.register_component("faiss-0", lambda: info)

        mock_logger = MagicMock()
        monitor.set_memory_logger(mock_logger)

        monitor.record_memory_stats()

        mock_logger.write_snapshot.assert_called_once()
        snapshot = mock_logger.write_snapshot.call_args[0][0]
        assert isinstance(snapshot, MemorySnapshot)
        # NOTE: component_name is "unknown" because MemoryInfo doesn't carry
        # component_name; MemorySnapshot.from_memory_info() defaults to "unknown"
        assert snapshot.component_name == "unknown"
        assert snapshot.capacity_bytes == 8 * 1024**3

    def test_logger_not_called_when_not_set(self):
        monitor = ResourceMonitor()
        info = _make_memory_info()
        monitor.register_component("faiss-0", lambda: info)

        # No logger set — should not raise
        monitor.record_memory_stats()

    def test_logger_failure_is_swallowed(self):
        monitor = ResourceMonitor()
        info = _make_memory_info()
        monitor.register_component("faiss-0", lambda: info)

        mock_logger = MagicMock()
        mock_logger.write_snapshot.side_effect = OSError("disk full")
        monitor.set_memory_logger(mock_logger)

        # Should not raise
        monitor.record_memory_stats()

    def test_getter_exception_skips_logger(self):
        monitor = ResourceMonitor()
        bad_getter = lambda: (_ for _ in ()).throw(RuntimeError("fail"))
        monitor.register_component("bad", bad_getter)

        mock_logger = MagicMock()
        monitor.set_memory_logger(mock_logger)

        monitor.record_memory_stats()
        mock_logger.write_snapshot.assert_not_called()


class TestRecordScalingEventWithLogger:
    """Test record_scaling_event with logger integration."""

    def test_logger_write_scaling_event_called(self):
        monitor = ResourceMonitor()
        mock_logger = MagicMock()
        monitor.set_memory_logger(mock_logger)

        event = ScalingEvent(
            timestamp=datetime.now(),
            event_type="rebalance",
            component_name="faiss-0",
            bytes_changed=4 * 1024**3,
            reason="budget_set",
            priority=PriorityTier.HIGH,
            success=True,
        )
        monitor.record_scaling_event(event)

        mock_logger.write_scaling_event.assert_called_once()
        logged_event = mock_logger.write_scaling_event.call_args[0][0]
        assert isinstance(logged_event, ScalingEvent)
        assert logged_event.component_name == "faiss-0"

    def test_scaling_event_logger_not_called_when_not_set(self):
        monitor = ResourceMonitor()
        event = ScalingEvent(
            timestamp=datetime.now(),
            event_type="rebalance",
            component_name="faiss-0",
            bytes_changed=0,
            reason="test",
        )
        # No logger set — should not raise
        monitor.record_scaling_event(event)

    def test_scaling_event_logger_failure_is_swallowed(self):
        monitor = ResourceMonitor()
        mock_logger = MagicMock()
        mock_logger.write_scaling_event.side_effect = OSError("disk full")
        monitor.set_memory_logger(mock_logger)

        event = ScalingEvent(
            timestamp=datetime.now(),
            event_type="rebalance",
            component_name="faiss-0",
            bytes_changed=0,
            reason="test",
        )
        # Should not raise
        monitor.record_scaling_event(event)
