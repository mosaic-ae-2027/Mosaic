"""
Policy Engine for priority-based QoS enforcement.

NOTE: Simplified: removed PriorityPolicy (redundant with MemoryConfig),
removed set_policy/get_policy, removed select_preemption_victim (no more eviction).
Uses MemoryConfig directly for all policy checks.
"""

import threading
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, List, Optional

from ..registry import ComponentHandle, ComponentRegistry
from ..types import (
    MemoryInfo,
    PolicyViolation,
    PriorityTier,
)


@dataclass
class _LatencyTracker:
    """EWMA-based latency tracker for SLO checking.

    Tracks exponential weighted moving average of batch latency.
    Uses last_update_ts_us as dedup key to avoid counting the same
    batch multiple times across consecutive check_violation() calls.

    alpha=0.3 means ~3 consecutive batches above SLO will push EWMA over;
    a single spike raises EWMA by only 30% of the excess.
    """

    alpha: float = 0.3
    _ewma_us: Optional[float] = field(default=None, init=False)
    _last_ts_us: int = field(default=0, init=False)

    def update(self, latency_us: int, ts_us: int) -> bool:
        """Update EWMA with a new sample.

        Args:
            latency_us: Batch latency in microseconds.
            ts_us: Monotonic timestamp of the batch (last_update_ts_us from ServingInfo).

        Returns:
            True if the sample was accepted (new timestamp); False if duplicate/invalid.
        """
        if ts_us <= self._last_ts_us or latency_us <= 0:
            return False
        self._last_ts_us = ts_us
        if self._ewma_us is None:
            self._ewma_us = float(latency_us)
        else:
            self._ewma_us = self.alpha * latency_us + (1 - self.alpha) * self._ewma_us
        return True

    @property
    def ewma_ms(self) -> Optional[float]:
        """Current EWMA in milliseconds. None if no samples have been accepted yet."""
        return self._ewma_us / 1000.0 if self._ewma_us is not None else None


class PolicyEngine:
    """Enforces priority policies across components.

    Monitors components for policy violations including:
    - Memory limits exceeded
    - Health degradation
    - Latency SLO (when latency_slo_ms is set in MemoryConfig)
    """

    def __init__(self, registry: ComponentRegistry):
        self._registry = registry
        self._lock = threading.RLock()
        # NOTE: Per-component EWMA latency trackers for SLO checking.
        # State is maintained across check_violation() calls so the EWMA
        # accumulates over time. Cleared via clear_latency_tracker() on unregister.
        self._latency_trackers: Dict[str, _LatencyTracker] = {}

    def check_violation(self, component_name: str) -> Optional[PolicyViolation]:
        """Check if a component violates its policy.

        Uses MemoryConfig directly from the component handle.

        Args:
            component_name: Component to check

        Returns:
            PolicyViolation if violation found, None otherwise
        """
        with self._lock:
            try:
                handle = self._registry.get(component_name)
            except Exception:
                return None

            config = handle.memory_config

            # Check memory limit violation
            try:
                stats = handle.connector.get_memory_stats()
                if stats.used_bytes > config.max_limit:
                    return PolicyViolation(
                        component_name=component_name,
                        violation_type="memory_exceeded",
                        message=f"Memory usage ({stats.used_bytes}) exceeds max limit ({config.max_limit})",
                        severity="critical",
                        details={
                            "used_bytes": stats.used_bytes,
                            "max_limit": config.max_limit
                        }
                    )
            except Exception as e:
                return PolicyViolation(
                    component_name=component_name,
                    violation_type="health_check_failed",
                    message=f"Failed to check memory stats: {e}",
                    severity="warning"
                )

            # Check health status
            try:
                status = handle.connector.get_status()
                if status.state == "error":
                    return PolicyViolation(
                        component_name=component_name,
                        violation_type="unhealthy",
                        message=f"Component in error state: {status.error_message}",
                        severity="critical",
                        details={"error": status.error_message}
                    )
                elif status.state == "degraded":
                    return PolicyViolation(
                        component_name=component_name,
                        violation_type="degraded",
                        message="Component in degraded state",
                        severity="warning"
                    )
            except Exception as e:
                return PolicyViolation(
                    component_name=component_name,
                    violation_type="health_check_failed",
                    message=f"Failed to check component status: {e}",
                    severity="warning"
                )

            # NOTE: Check latency SLO via EWMA of last_batch_latency_us.
            # Only active when latency_slo_ms is set and the component reports
            # serving stats (is_active=True). Deduplication via last_update_ts_us
            # prevents the same batch from being counted multiple times across
            # consecutive check_violation() calls.
            slo_ms = config.latency_slo_ms
            if slo_ms is not None and slo_ms > 0:
                try:
                    info = handle.connector.get_serving_info()
                    if info.is_active and info.last_batch_latency_us > 0:
                        if component_name not in self._latency_trackers:
                            self._latency_trackers[component_name] = _LatencyTracker()
                        tracker = self._latency_trackers[component_name]
                        tracker.update(info.last_batch_latency_us, info.last_update_ts_us)
                        ewma_ms = tracker.ewma_ms
                        if ewma_ms is not None and ewma_ms > slo_ms:
                            severity = "critical" if ewma_ms > 2 * slo_ms else "warning"
                            return PolicyViolation(
                                component_name=component_name,
                                violation_type="latency_slo",
                                message=(
                                    f"Latency EWMA ({ewma_ms:.1f}ms) exceeds "
                                    f"SLO ({slo_ms}ms)"
                                ),
                                severity=severity,
                                details={
                                    "latency_ewma_ms": round(ewma_ms, 2),
                                    "latency_slo_ms": slo_ms,
                                    "last_batch_latency_ms": round(
                                        info.last_batch_latency_us / 1000.0, 2
                                    ),
                                },
                            )
                except Exception as e:
                    return PolicyViolation(
                        component_name=component_name,
                        violation_type="latency_check_failed",
                        message=f"Failed to check latency SLO: {e}",
                        severity="warning",
                    )

            return None

    def check_allocation(
        self,
        component_name: str,
        bytes_requested: int
    ) -> Optional[PolicyViolation]:
        """Check if a budget change would violate policy.

        Args:
            component_name: Component to check
            bytes_requested: New budget bytes

        Returns:
            PolicyViolation if budget would violate policy, None otherwise
        """
        with self._lock:
            try:
                handle = self._registry.get(component_name)
            except Exception:
                return PolicyViolation(
                    component_name=component_name,
                    violation_type="component_not_found",
                    message=f"Component '{component_name}' not found",
                    severity="critical"
                )

            max_limit = handle.memory_config.max_limit

            try:
                stats = handle.connector.get_memory_stats()
                projected_usage = stats.used_bytes + bytes_requested

                if projected_usage > max_limit:
                    return PolicyViolation(
                        component_name=component_name,
                        violation_type="allocation_would_exceed_limit",
                        message=f"Allocation would exceed max limit (projected: {projected_usage}, limit: {max_limit})",
                        severity="warning",
                        details={
                            "current_usage": stats.used_bytes,
                            "requested": bytes_requested,
                            "projected": projected_usage,
                            "limit": max_limit
                        }
                    )
            except Exception as e:
                return PolicyViolation(
                    component_name=component_name,
                    violation_type="allocation_check_failed",
                    message=f"Failed to check allocation: {e}",
                    severity="warning"
                )

            return None

    def list_violations(self) -> List[PolicyViolation]:
        """List all policy violations across all components.

        Returns:
            List of PolicyViolation objects
        """
        violations = []
        for handle in self._registry.list_components():
            v = self.check_violation(handle.name)
            if v:
                violations.append(v)
        return violations

    def audit(self) -> Dict[str, any]:
        """Perform a full policy audit.

        Returns:
            Dictionary with audit results
        """
        results = {
            "timestamp": datetime.now().isoformat(),
            "components_checked": 0,
            "violations_found": 0,
            "violations": [],
            "summary": {}
        }

        for handle in self._registry.list_components():
            results["components_checked"] += 1
            v = self.check_violation(handle.name)
            if v:
                results["violations_found"] += 1
                results["violations"].append({
                    "component": v.component_name,
                    "type": v.violation_type,
                    "severity": v.severity,
                    "message": v.message
                })

        severity_counts = {}
        for v in results["violations"]:
            sev = v["severity"]
            severity_counts[sev] = severity_counts.get(sev, 0) + 1
        results["summary"]["by_severity"] = severity_counts

        # NOTE: Include latency SLO compliance status for components
        # that have latency_slo_ms configured. ewma_ms=None means no samples yet
        # (compliant by default — absence of data is not a violation).
        latency_slo_status: Dict[str, dict] = {}
        with self._lock:
            trackers_snapshot = dict(self._latency_trackers)
        for handle in self._registry.list_components():
            slo_ms = handle.memory_config.latency_slo_ms
            if slo_ms is None:
                continue
            tracker = trackers_snapshot.get(handle.name)
            ewma_ms = tracker.ewma_ms if tracker is not None else None
            latency_slo_status[handle.name] = {
                "slo_ms": slo_ms,
                "ewma_ms": round(ewma_ms, 2) if ewma_ms is not None else None,
                "compliant": ewma_ms is None or ewma_ms <= slo_ms,
            }
        results["latency_slo_status"] = latency_slo_status

        return results

    def clear_latency_tracker(self, component_name: str) -> None:
        """Remove the EWMA latency tracker for a component.

        Should be called when a component is unregistered to release state.

        Args:
            component_name: Component whose tracker should be removed.
        """
        with self._lock:
            self._latency_trackers.pop(component_name, None)
