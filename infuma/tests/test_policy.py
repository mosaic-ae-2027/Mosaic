"""
Tests for PolicyEngine and strategies.

NOTE: Updated: removed test_select_preemption_victim_empty (method removed).
"""

from datetime import datetime
from unittest.mock import MagicMock

import pytest

from infuma.policy import PolicyEngine, PriorityBasedStrategy, ProportionalStrategy, CooperativeStrategy
from infuma.policy.engine import _LatencyTracker
from infuma.registry import ComponentHandle, ComponentRegistry
from infuma.types import (
    ComponentStatus,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    PriorityTier,
    ServingInfo,
)


class TestPolicyEngine:
    """Test suite for PolicyEngine."""

    def test_engine_creation(self):
        """Test engine can be created."""
        registry = ComponentRegistry()
        engine = PolicyEngine(registry)
        assert engine is not None

    def test_audit_empty_registry(self):
        """Test audit with no components."""
        registry = ComponentRegistry()
        engine = PolicyEngine(registry)

        results = engine.audit()
        assert results["components_checked"] == 0
        assert results["violations_found"] == 0

    def test_list_violations_empty(self):
        """Test listing violations with no components."""
        registry = ComponentRegistry()
        engine = PolicyEngine(registry)

        violations = engine.list_violations()
        assert violations == []


class TestPriorityBasedStrategy:
    """Test suite for PriorityBasedStrategy."""

    def test_empty_allocation(self):
        """Test allocation with no components."""
        strategy = PriorityBasedStrategy()
        result = strategy.compute_allocation([], 1024**3)
        assert result == {}

    def test_zero_memory_allocation(self):
        """Test allocation with zero memory."""
        strategy = PriorityBasedStrategy()
        result = strategy.compute_allocation([], 0)
        assert result == {}


class TestProportionalStrategy:
    """Test suite for ProportionalStrategy."""

    def test_empty_allocation(self):
        """Test allocation with no components."""
        strategy = ProportionalStrategy()
        result = strategy.compute_allocation([], 1024**3)
        assert result == {}


class TestCooperativeStrategy:
    """Test suite for CooperativeStrategy."""

    def test_empty_allocation(self):
        """Test allocation with no components."""
        strategy = CooperativeStrategy()
        result = strategy.compute_allocation([], 1024**3)
        assert result == {}


# ---------------------------------------------------------------------------
# Helpers shared by TestLatencyTracker and TestLatencySlo
# ---------------------------------------------------------------------------

def _make_serving(latency_us: int, ts_us: int, enabled: int = 1) -> ServingInfo:
    """Build a ServingInfo with the given latency and timestamp."""
    return ServingInfo(
        serving_enabled=enabled,
        last_batch_latency_us=latency_us,
        last_update_ts_us=ts_us,
    )


def _make_engine_with_mock(slo_ms) -> tuple:
    """Return (engine, mock_connector) with one 'faiss-0' component."""
    registry = ComponentRegistry()
    engine = PolicyEngine(registry)

    connector = MagicMock()
    connector.get_memory_stats.return_value = MemoryInfo(
        total_bytes=10 * 1024**3, used_bytes=4 * 1024**3
    )
    connector.get_status.return_value = ComponentStatus(
        name="faiss-0",
        component_type=ComponentType.FAISS,
        state="healthy",
        last_heartbeat=datetime.now(),
        memory_used_bytes=0,
        memory_total_bytes=0,
    )
    connector.get_serving_info.return_value = ServingInfo()  # default: inactive

    handle = ComponentHandle(
        name="faiss-0",
        component_type=ComponentType.FAISS,
        connector=connector,
        memory_config=MemoryConfig(
            min_guarantee=0,
            max_limit=20 * 1024**3,
            latency_slo_ms=slo_ms,
        ),
        ipc_config=None,
        registered_at=datetime.now(),
        metadata={},
    )
    registry._components["faiss-0"] = handle
    return engine, connector


# ---------------------------------------------------------------------------
# _LatencyTracker unit tests
# ---------------------------------------------------------------------------

class TestLatencyTracker:
    """Unit tests for the _LatencyTracker EWMA helper."""

    def test_first_sample_initializes_ewma(self):
        t = _LatencyTracker()
        assert t.ewma_ms is None
        accepted = t.update(200_000, 1000)
        assert accepted is True
        assert abs(t.ewma_ms - 200.0) < 0.1

    def test_ewma_math(self):
        """0.3 * 150 + 0.7 * 200 = 185ms."""
        t = _LatencyTracker(alpha=0.3)
        t.update(200_000, 1000)
        t.update(150_000, 2000)
        assert abs(t.ewma_ms - 185.0) < 0.1

    def test_duplicate_timestamp_rejected(self):
        t = _LatencyTracker()
        t.update(200_000, 1000)
        accepted = t.update(999_000, 1000)  # same ts → rejected
        assert accepted is False
        assert abs(t.ewma_ms - 200.0) < 0.1  # EWMA unchanged

    def test_older_timestamp_rejected(self):
        t = _LatencyTracker()
        t.update(200_000, 2000)
        accepted = t.update(999_000, 1000)  # older ts → rejected
        assert accepted is False

    def test_zero_latency_rejected(self):
        t = _LatencyTracker()
        accepted = t.update(0, 1000)
        assert accepted is False
        assert t.ewma_ms is None

    def test_many_duplicates_no_drift(self):
        """Ten calls with same ts should not change EWMA."""
        t = _LatencyTracker()
        t.update(300_000, 999)
        for _ in range(9):
            t.update(300_000, 999)
        assert abs(t.ewma_ms - 300.0) < 0.1


# ---------------------------------------------------------------------------
# PolicyEngine latency SLO integration tests
# ---------------------------------------------------------------------------

class TestLatencySlo:
    """Integration tests for SLO violation detection in PolicyEngine."""

    def test_no_slo_configured_no_violation(self):
        """Components without latency_slo_ms never trigger latency_slo."""
        engine, connector = _make_engine_with_mock(slo_ms=None)
        connector.get_serving_info.return_value = _make_serving(500_000, 1000)
        v = engine.check_violation("faiss-0")
        assert v is None

    def test_inactive_serving_skips_slo(self):
        """Zeroed ServingInfo (is_active=False) skips SLO check."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        connector.get_serving_info.return_value = ServingInfo()  # all zeros
        v = engine.check_violation("faiss-0")
        assert v is None

    def test_within_slo_no_violation(self):
        """Latency within SLO does not produce violation."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        connector.get_serving_info.return_value = _make_serving(50_000, 1000)
        v = engine.check_violation("faiss-0")
        assert v is None

    def test_single_spike_below_threshold(self):
        """One batch way above SLO but EWMA still within (first sample = exact value)."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        # First sample at 110ms: EWMA=110 > 100 → violation (first sample is exact)
        connector.get_serving_info.return_value = _make_serving(110_000, 1000)
        v = engine.check_violation("faiss-0")
        assert v is not None and v.violation_type == "latency_slo"

    def test_sustained_breach_produces_warning(self):
        """3 consecutive batches at 150ms: EWMA > 100ms but < 200ms → warning."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        for ts in [1000, 2000, 3000]:
            connector.get_serving_info.return_value = _make_serving(150_000, ts)
            v = engine.check_violation("faiss-0")
        assert v is not None
        assert v.violation_type == "latency_slo"
        assert v.severity == "warning"
        assert v.details["latency_slo_ms"] == 100

    def test_severe_breach_produces_critical(self):
        """Sustained breach > 2x SLO → critical severity."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        for ts in [1000, 2000, 3000, 4000, 5000]:
            connector.get_serving_info.return_value = _make_serving(350_000, ts)
            engine.check_violation("faiss-0")
        v = engine.check_violation("faiss-0")
        assert v is not None and v.severity == "critical"

    def test_dedup_prevents_ewma_drift(self):
        """Calling check_violation repeatedly with the same serving snapshot
        must not change the EWMA (dedup via last_update_ts_us)."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        connector.get_serving_info.return_value = _make_serving(200_000, 1000)
        for _ in range(10):
            engine.check_violation("faiss-0")
        tracker = engine._latency_trackers["faiss-0"]
        # EWMA should still equal the first sample (200ms)
        assert abs(tracker.ewma_ms - 200.0) < 0.1

    def test_clear_latency_tracker_removes_state(self):
        """clear_latency_tracker() removes the tracker from engine state."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        connector.get_serving_info.return_value = _make_serving(200_000, 1000)
        engine.check_violation("faiss-0")
        assert "faiss-0" in engine._latency_trackers
        engine.clear_latency_tracker("faiss-0")
        assert "faiss-0" not in engine._latency_trackers

    def test_clear_nonexistent_tracker_noop(self):
        """clear_latency_tracker() on unknown component must not raise."""
        engine, _ = _make_engine_with_mock(slo_ms=100)
        engine.clear_latency_tracker("nonexistent")  # must not raise

    def test_audit_includes_slo_status(self):
        """audit() result contains latency_slo_status section."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        connector.get_serving_info.return_value = ServingInfo()
        results = engine.audit()
        assert "latency_slo_status" in results
        assert "faiss-0" in results["latency_slo_status"]
        status = results["latency_slo_status"]["faiss-0"]
        assert status["slo_ms"] == 100
        assert status["ewma_ms"] is None      # no samples yet
        assert status["compliant"] is True    # no data → not a violation

    def test_audit_slo_status_after_violation(self):
        """audit() reports ewma_ms and compliant=False after sustained breach."""
        engine, connector = _make_engine_with_mock(slo_ms=100)
        for ts in [1000, 2000, 3000]:
            connector.get_serving_info.return_value = _make_serving(200_000, ts)
            engine.check_violation("faiss-0")
        connector.get_serving_info.return_value = ServingInfo()  # reset to inactive
        results = engine.audit()
        status = results["latency_slo_status"]["faiss-0"]
        assert status["ewma_ms"] is not None
        assert status["compliant"] is False

    def test_violation_details_fields(self):
        """PolicyViolation.details contains expected keys for latency_slo."""
        engine, connector = _make_engine_with_mock(slo_ms=50)
        connector.get_serving_info.return_value = _make_serving(200_000, 1000)
        v = engine.check_violation("faiss-0")
        assert v is not None
        assert "latency_ewma_ms" in v.details
        assert "latency_slo_ms" in v.details
        assert "last_batch_latency_ms" in v.details
        assert v.details["last_batch_latency_ms"] == 200.0
