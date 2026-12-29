"""
Tests for MemoryOrchestrator and ResourceMonitor.

NOTE: Updated for budget-based rebalance API. Removed
TestCrossComponentAllocator and TestMemoryStatsCollector (modules deleted).
"""

import pytest
from datetime import datetime

from infuma.memory import MemoryOrchestrator
from infuma.monitoring.resource_monitor import ResourceMonitor
from infuma.policy.strategies import CooperativeStrategy
from infuma.registry import ComponentRegistry
from infuma.types import MemoryInfo, MemorySnapshot, PriorityTier, ScalingEvent


class TestMemoryOrchestrator:
    """Test suite for MemoryOrchestrator."""

    def test_orchestrator_creation(self):
        """Test orchestrator can be created."""
        registry = ComponentRegistry()
        orchestrator = MemoryOrchestrator(registry)
        assert orchestrator is not None

    def test_orchestrator_with_event_recorder(self):
        """Test orchestrator can be created with event recorder."""
        registry = ComponentRegistry()
        recorded_events = []

        def recorder(event):
            recorded_events.append(event)

        orchestrator = MemoryOrchestrator(registry, event_recorder=recorder)
        assert orchestrator._event_recorder is not None

    def test_get_system_stats_empty(self):
        """Test getting stats with no components."""
        registry = ComponentRegistry()
        orchestrator = MemoryOrchestrator(registry)

        stats = orchestrator.get_system_memory_stats()
        assert stats.total_bytes == 0
        assert stats.used_bytes == 0

    # NOTE: Test new budget-based rebalance API
    def test_rebalance_empty_registry(self):
        """Test rebalance with empty registry."""
        registry = ComponentRegistry()
        orchestrator = MemoryOrchestrator(registry)

        strategy = CooperativeStrategy()
        targets = orchestrator.rebalance(strategy, total_budget=10 * 1024**3, dry_run=True)
        assert targets == {}


class TestResourceMonitor:
    """Test suite for ResourceMonitor."""

    def test_monitor_creation(self):
        """Test monitor can be created."""
        monitor = ResourceMonitor()
        assert monitor is not None

    def test_register_component(self):
        """Test registering a component for monitoring."""
        monitor = ResourceMonitor()

        def stats_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=512 * 1024**2,
                prealloc_bytes=512 * 1024**2
            )

        monitor.register_component("test-component", stats_getter)
        summary = monitor.get_current_summary()
        # get_current_summary returns live stats even before snapshots are recorded
        assert "test-component" in summary
        assert summary["test-component"]["snapshot_count"] == 0

    def test_record_memory_stats(self):
        """Test recording memory stats."""
        monitor = ResourceMonitor()

        def stats_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=512 * 1024**2,
                prealloc_bytes=512 * 1024**2
            )

        monitor.register_component("test-component", stats_getter)
        monitor.record_memory_stats()

        summary = monitor.get_current_summary()
        assert "test-component" in summary
        assert summary["test-component"]["current_capacity_bytes"] == 1024**3
        assert summary["test-component"]["current_used_bytes"] == 512 * 1024**2
        assert summary["test-component"]["snapshot_count"] == 1

    def test_record_scaling_event(self):
        """Test recording scaling events."""
        monitor = ResourceMonitor()

        event = ScalingEvent(
            timestamp=datetime.now(),
            event_type="rebalance",
            component_name="test-component",
            bytes_changed=1024**2,
            reason="test",
            priority=PriorityTier.HIGH,
            success=True
        )

        monitor.record_scaling_event(event)
        events = monitor.get_scaling_log()

        assert len(events) == 1
        assert events[0].event_type == "rebalance"
        assert events[0].component_name == "test-component"

    def test_get_capacity_history(self):
        """Test getting capacity history."""
        monitor = ResourceMonitor()

        def stats_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=512 * 1024**2,
                prealloc_bytes=512 * 1024**2
            )

        monitor.register_component("test-component", stats_getter)

        monitor.record_memory_stats()
        monitor.record_memory_stats()
        monitor.record_memory_stats()

        history = monitor.get_capacity_history("test-component")
        assert len(history) == 3

    def test_get_scaling_log_filters(self):
        """Test scaling log filtering."""
        monitor = ResourceMonitor()

        for ev_type in ["rebalance", "budget_set", "rebalance", "budget_set"]:
            event = ScalingEvent(
                timestamp=datetime.now(),
                event_type=ev_type,
                component_name="test-component",
                bytes_changed=1024,
                reason="test",
                success=True
            )
            monitor.record_scaling_event(event)

        rebalance_events = monitor.get_scaling_log(event_type="rebalance")
        assert len(rebalance_events) == 2

        events = monitor.get_scaling_log(component_name="test-component")
        assert len(events) == 4

    def test_history_trim(self):
        """Test that history is trimmed to limit."""
        monitor = ResourceMonitor(history_limit=5)

        def stats_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=512 * 1024**2,
                prealloc_bytes=512 * 1024**2
            )

        monitor.register_component("test-component", stats_getter)

        for _ in range(10):
            monitor.record_memory_stats()

        history = monitor.get_capacity_history("test-component")
        assert len(history) == 5

    def test_clear_history(self):
        """Test clearing history."""
        monitor = ResourceMonitor()

        def stats_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=512 * 1024**2,
                prealloc_bytes=512 * 1024**2
            )

        monitor.register_component("test-component", stats_getter)
        monitor.record_memory_stats()

        monitor.clear_history("test-component")
        history = monitor.get_capacity_history("test-component")
        assert len(history) == 0

    def test_clear_scaling_log(self):
        """Test clearing scaling log."""
        monitor = ResourceMonitor()

        event = ScalingEvent(
            timestamp=datetime.now(),
            event_type="rebalance",
            component_name="test",
            bytes_changed=1024,
            reason="test",
            success=True
        )
        monitor.record_scaling_event(event)

        monitor.clear_scaling_log()
        events = monitor.get_scaling_log()
        assert len(events) == 0

    def test_memory_snapshot_from_stats(self):
        """Test creating MemorySnapshot from MemoryInfo."""
        stats = MemoryInfo(
            total_bytes=1024**3,
            used_bytes=512 * 1024**2,
            prealloc_bytes=512 * 1024**2,
            component_name="test-component"
        )

        snapshot = MemorySnapshot.from_memory_info(stats)

        assert snapshot.component_name == "test-component"
        assert snapshot.capacity_bytes == 1024**3
        assert snapshot.used_bytes == 512 * 1024**2
        assert snapshot.utilization == 0.5

    # NOTE: Test auto-trigger callback
    def test_pressure_auto_trigger(self):
        """Test that rebalance_callback fires when pressure exceeds threshold."""
        triggered = []
        monitor = ResourceMonitor(
            rebalance_callback=lambda: triggered.append(True),
            pressure_threshold=0.5
        )

        # Component at 80% utilization (above 50% threshold)
        def high_util_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=int(0.8 * 1024**3),
                prealloc_bytes=0
            )

        monitor.register_component("high-util", high_util_getter)
        monitor.record_memory_stats()

        assert len(triggered) == 1

    def test_no_trigger_below_threshold(self):
        """Test that callback does not fire below threshold."""
        triggered = []
        monitor = ResourceMonitor(
            rebalance_callback=lambda: triggered.append(True),
            pressure_threshold=0.9
        )

        # Component at 50% utilization (below 90% threshold)
        def low_util_getter():
            return MemoryInfo(
                total_bytes=1024**3,
                used_bytes=int(0.5 * 1024**3),
                prealloc_bytes=0
            )

        monitor.register_component("low-util", low_util_getter)
        monitor.record_memory_stats()

        assert len(triggered) == 0
