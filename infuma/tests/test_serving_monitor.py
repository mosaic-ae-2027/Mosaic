"""
Tests for ResourceMonitor ServingInfo collection.
"""

from datetime import datetime
from unittest.mock import MagicMock

import pytest

from infuma.monitoring.resource_monitor import ResourceMonitor
from infuma.types import ServingInfo, ServingSnapshot


def _make_serving(
    enabled: int = 1,
    arrival: int = 0,
    completion: int = 0,
    pending: int = 0,
    batch: int = 0,
    latency_us: int = 0,
    ts_us: int = 0,
) -> ServingInfo:
    return ServingInfo(
        serving_enabled=enabled,
        arrival_count=arrival,
        completion_count=completion,
        pending_count=pending,
        batch_count=batch,
        last_batch_latency_us=latency_us,
        last_update_ts_us=ts_us,
    )


class TestServingGetterRegistration:
    """Test register/unregister serving getters."""

    def test_register_and_unregister(self):
        monitor = ResourceMonitor()
        getter = lambda: ServingInfo()
        monitor.register_serving_getter("faiss-0", getter)
        assert "faiss-0" in monitor._serving_getters

        monitor.unregister_serving_getter("faiss-0")
        assert "faiss-0" not in monitor._serving_getters
        assert "faiss-0" not in monitor._serving_prev
        assert "faiss-0" not in monitor._serving_history

    def test_unregister_nonexistent_is_noop(self):
        monitor = ResourceMonitor()
        monitor.unregister_serving_getter("nonexistent")  # should not raise


class TestRecordServingStats:
    """Test record_serving_stats rate computation."""

    def test_first_sample_has_zero_rates(self):
        """First snapshot should have zero rates (no previous to diff against)."""
        monitor = ResourceMonitor()
        info = _make_serving(arrival=100, completion=90, ts_us=1000)
        monitor.register_serving_getter("faiss-0", lambda: info)

        monitor.record_serving_stats()
        history = monitor.get_serving_history("faiss-0")

        assert len(history) == 1
        assert history[0].arrival_rate_rps == 0.0
        assert history[0].throughput_rps == 0.0
        assert history[0].arrival_count == 100

    def test_second_sample_computes_rates(self):
        """Second snapshot should compute rates by diffing against first."""
        monitor = ResourceMonitor()
        info1 = _make_serving(arrival=100, completion=90, ts_us=1_000_000)
        info2 = _make_serving(arrival=200, completion=180, ts_us=2_000_000)

        call_count = [0]
        def getter():
            call_count[0] += 1
            return info1 if call_count[0] == 1 else info2

        monitor.register_serving_getter("faiss-0", getter)

        monitor.record_serving_stats()  # first sample
        monitor.record_serving_stats()  # second sample — rates computed

        history = monitor.get_serving_history("faiss-0")
        assert len(history) == 2
        latest = history[0]  # newest first
        # 100 arrivals in 1s = 100 rps
        assert abs(latest.arrival_rate_rps - 100.0) < 0.1
        assert abs(latest.throughput_rps - 90.0) < 0.1

    def test_inactive_component_zero_rates(self):
        """If ServingInfo is inactive (ts=0), rates should be zero."""
        monitor = ResourceMonitor()
        info = _make_serving(ts_us=0)  # inactive
        monitor.register_serving_getter("faiss-0", lambda: info)

        monitor.record_serving_stats()
        history = monitor.get_serving_history("faiss-0")
        assert len(history) == 1
        assert history[0].arrival_rate_rps == 0.0

    def test_getter_exception_skips_component(self):
        """If getter raises, the component is skipped silently."""
        monitor = ResourceMonitor()
        bad_getter = lambda: (_ for _ in ()).throw(RuntimeError("fail"))
        monitor.register_serving_getter("bad", bad_getter)

        monitor.record_serving_stats()  # should not raise
        assert len(monitor.get_serving_history("bad")) == 0


class TestServingHistory:
    """Test serving history retrieval."""

    def test_get_serving_history_empty(self):
        monitor = ResourceMonitor()
        assert monitor.get_serving_history("nonexistent") == []

    def test_get_serving_history_with_since_filter(self):
        monitor = ResourceMonitor()
        info = _make_serving(arrival=100, ts_us=1000)
        monitor.register_serving_getter("faiss-0", lambda: info)

        monitor.record_serving_stats()
        history = monitor.get_serving_history("faiss-0")
        assert len(history) == 1

        # Filter with a future timestamp should return nothing
        future = datetime(2099, 1, 1)
        assert len(monitor.get_serving_history("faiss-0", since=future)) == 0

    def test_get_serving_history_limit(self):
        monitor = ResourceMonitor()
        info = _make_serving(arrival=100, ts_us=1000)
        monitor.register_serving_getter("faiss-0", lambda: info)

        for _ in range(5):
            monitor.record_serving_stats()

        history = monitor.get_serving_history("faiss-0", limit=2)
        assert len(history) == 2


class TestServingSummary:
    """Test current serving summary."""

    def test_empty_summary(self):
        monitor = ResourceMonitor()
        assert monitor.get_current_serving_summary() == {}

    def test_summary_after_collection(self):
        monitor = ResourceMonitor()
        info = _make_serving(arrival=100, completion=90, ts_us=1000)
        monitor.register_serving_getter("faiss-0", lambda: info)

        monitor.record_serving_stats()
        summary = monitor.get_current_serving_summary()
        assert "faiss-0" in summary
        assert summary["faiss-0"]["snapshot_count"] == 1
        assert summary["faiss-0"]["pending_count"] == 0


class TestServingLoggerIntegration:
    """Test serving logger integration."""

    def test_logger_write_called(self):
        monitor = ResourceMonitor()
        info = _make_serving(arrival=100, ts_us=1000)
        monitor.register_serving_getter("faiss-0", lambda: info)

        mock_logger = MagicMock()
        monitor.set_serving_logger(mock_logger)

        monitor.record_serving_stats()

        mock_logger.write.assert_called_once()
        snapshot = mock_logger.write.call_args[0][0]
        assert isinstance(snapshot, ServingSnapshot)
        assert snapshot.component_name == "faiss-0"

    def test_logger_failure_is_swallowed(self):
        monitor = ResourceMonitor()
        info = _make_serving(arrival=100, ts_us=1000)
        monitor.register_serving_getter("faiss-0", lambda: info)

        mock_logger = MagicMock()
        mock_logger.write.side_effect = OSError("disk full")
        monitor.set_serving_logger(mock_logger)

        # Should not raise
        monitor.record_serving_stats()
