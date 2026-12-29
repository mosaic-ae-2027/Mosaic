"""
Resource Monitor for memory capacity/usage tracking and scaling event logging.

Provides centralized monitoring of:
- Memory capacity and usage history for registered components
- Serving performance stats (arrival/throughput/latency) for registered components
- Scaling events (allocate, preemption, rebalance, evict)
"""

import logging
import threading
import time
from collections import defaultdict
from datetime import datetime
from typing import Any, Callable, Dict, List, Optional

from ..types import MemoryInfo, MemorySnapshot, ScalingEvent, ServingInfo, ServingSnapshot

logger = logging.getLogger(__name__)

# NOTE: Default idle window (mirrors Faiss EngineObservabilityLogger).
# When a component shows no arrivals/completions/pending work for this many
# seconds, periodic JSONL writes for that component pause until the next
# request. ScalingEvent records are NOT gated (they are event-driven).
DEFAULT_IDLE_PAUSE_S: float = 5.0


class ResourceMonitor:
    """Monitors memory capacity/usage and records scaling events.

    Thread-safe implementation that collects memory snapshots periodically
    and records all scaling operations for analysis.
    """

    def __init__(
        self,
        history_limit: int = 10000,
    ):
        """Initialize the ResourceMonitor.

        Args:
            history_limit: Maximum number of snapshots to keep per component
        """
        self._history: Dict[str, List[MemorySnapshot]] = defaultdict(list)
        self._scaling_log: List[ScalingEvent] = []
        self._history_limit = history_limit
        self._components: Dict[str, Callable[[], MemoryInfo]] = {}
        self._lock = threading.RLock()

        # NOTE: Memory logger for JSONL persistence (parallel to serving_logger)
        self._memory_logger: Optional[Any] = None  # MemoryStatsLogger, set via set_memory_logger

        # NOTE: ServingInfo collection (parallel to memory collection)
        self._serving_getters: Dict[str, Callable[[], ServingInfo]] = {}
        self._serving_prev: Dict[str, ServingInfo] = {}
        self._serving_history: Dict[str, List[ServingSnapshot]] = defaultdict(list)
        self._serving_logger: Optional[Any] = None  # ServingStatsLogger, set via set_serving_logger

        # NOTE: Per-component idle gating for periodic JSONL records.
        # Mirrors Faiss EngineObservabilityLogger.idle_pause_s: when a component
        # has no arrivals/completions/pending work for `_idle_pause_s` seconds,
        # both ServingStatsLogger and MemoryStatsLogger skip its periodic writes
        # until activity resumes. ScalingEvent records are unaffected.
        # Set to 0.0 to disable the gate (always write).
        self._idle_pause_s: float = DEFAULT_IDLE_PAUSE_S
        self._last_activity_mono: Dict[str, float] = {}
        self._idle_components: Dict[str, bool] = {}

    # =========================================================================
    # Memory logger (JSONL persistence)
    # =========================================================================

    def set_memory_logger(self, logger: Any) -> None:
        """Set the MemoryStatsLogger for writing snapshots and events to JSONL.

        Args:
            logger: MemoryStatsLogger instance (or None to disable)
        """
        with self._lock:
            self._memory_logger = logger

    def get_memory_logger(self) -> Optional[Any]:
        """Get the current MemoryStatsLogger instance."""
        with self._lock:
            return self._memory_logger

    # =========================================================================
    # Idle gating — pause periodic JSONL writes when components have no
    # arrivals/completions/pending work (mirrors Faiss observability behavior).
    # =========================================================================

    def set_idle_pause(self, idle_pause_s: float) -> None:
        """Configure the idle window for pausing periodic JSONL writes.

        When a component shows no arrivals/completions/pending work for
        ``idle_pause_s`` seconds, ServingStatsLogger and MemoryStatsLogger
        skip its periodic writes until activity resumes. ScalingEvent
        records (rebalance/preemption/evict/etc.) are NOT gated.

        Args:
            idle_pause_s: Window in seconds. ``0.0`` disables the gate
                (always write).
        """
        with self._lock:
            self._idle_pause_s = max(0.0, float(idle_pause_s))

    def _component_is_active_now(
        self, prev: Optional[ServingInfo], cur: ServingInfo,
    ) -> bool:
        """True iff arrivals/completions changed since last tick or pending>0.

        First-tick (``prev is None``) returns False — caller should seed
        the activity timestamp without flagging the component as active so
        a freshly-registered, dormant component does not look "busy".
        """
        if cur.pending_count > 0:
            return True
        if prev is None:
            return False
        if cur.arrival_count != prev.arrival_count:
            return True
        if cur.completion_count != prev.completion_count:
            return True
        return False

    def _is_component_paused(self, name: str) -> bool:
        """Whether periodic logger writes are currently paused for *name*."""
        if self._idle_pause_s <= 0.0:
            return False
        return bool(self._idle_components.get(name, False))

    def register_component(self, name: str, stats_getter: Callable[[], MemoryInfo]) -> None:
        """Register a component for monitoring.

        Args:
            name: Component name
            stats_getter: Callable that returns current MemoryInfo
        """
        with self._lock:
            self._components[name] = stats_getter

    def unregister_component(self, name: str) -> None:
        """Unregister a component from monitoring.

        Args:
            name: Component name
        """
        with self._lock:
            self._components.pop(name, None)
            self._history.pop(name, None)
            # Idle state is shared with the serving monitor; clean up only
            # if the component has no remaining serving getter.
            if name not in self._serving_getters:
                self._last_activity_mono.pop(name, None)
                self._idle_components.pop(name, None)

    def record_memory_stats(self) -> None:
        """Record current memory stats for all registered components.

        This should be called periodically by the background monitoring loop.
        The monitor records snapshots only; runtime scaling and rebalance
        decisions live outside this component.
        """
        with self._lock:
            total_capacity = 0
            total_used = 0

            for name, stats_getter in self._components.items():
                try:
                    info = stats_getter()
                    snapshot = MemorySnapshot.from_memory_info(info)
                    # NOTE: MemoryInfo from connectors carries no
                    # component_name (it's a value object). The registry knows
                    # the name; pass it through here so downstream JSONL
                    # consumers can correlate snapshots with components
                    # without falling back to the "unknown" placeholder.
                    if not snapshot.component_name or snapshot.component_name == "unknown":
                        from dataclasses import replace
                        snapshot = replace(snapshot, component_name=name)
                    self._history[name].append(snapshot)

                    if len(self._history[name]) > self._history_limit:
                        self._history[name] = self._history[name][-self._history_limit:]

                    # Write to memory logger if configured AND component is
                    # not currently paused by the idle gate. Skipping here is
                    # how the gate reduces JSONL volume during quiet periods.
                    if (
                        self._memory_logger is not None
                        and not self._is_component_paused(name)
                    ):
                        try:
                            self._memory_logger.write_snapshot(snapshot)
                        except Exception:
                            logger.debug(
                                "Failed to write memory snapshot for '%s' to logger",
                                name, exc_info=True,
                            )

                    total_capacity += info.total_bytes
                    total_used += info.used_bytes
                except Exception:
                    continue

    def record_scaling_event(self, event: ScalingEvent) -> None:
        """Record a scaling event.

        Args:
            event: The scaling event to record
        """
        with self._lock:
            self._scaling_log.append(event)

            # Write to memory logger if configured
            if self._memory_logger is not None:
                try:
                    self._memory_logger.write_scaling_event(event)
                except Exception:
                    logger.debug(
                        "Failed to write scaling event for '%s' to logger",
                        event.component_name, exc_info=True,
                    )

    def get_capacity_history(
        self,
        component_name: str,
        since: Optional[datetime] = None
    ) -> List[MemorySnapshot]:
        """Get memory capacity history for a component.

        Args:
            component_name: Component name
            since: Only return snapshots after this time

        Returns:
            List of MemorySnapshot objects, newest first
        """
        with self._lock:
            history = self._history.get(component_name, [])
            if since:
                history = [s for s in history if s.timestamp >= since]
            return list(reversed(history))

    def get_scaling_log(
        self,
        event_type: Optional[str] = None,
        component_name: Optional[str] = None,
        since: Optional[datetime] = None,
        limit: Optional[int] = None
    ) -> List[ScalingEvent]:
        """Get scaling event log with optional filters.

        Args:
            event_type: Filter by event type ("allocate", "preemption", "rebalance", "evict")
            component_name: Filter by component name
            since: Only return events after this time
            limit: Maximum number of events to return (newest first)

        Returns:
            List of ScalingEvent objects, newest first
        """
        with self._lock:
            events = list(self._scaling_log)

            if event_type:
                events = [e for e in events if e.event_type == event_type]
            if component_name:
                events = [e for e in events if e.component_name == component_name]
            if since:
                events = [e for e in events if e.timestamp >= since]

            events = list(reversed(events))
            if limit:
                events = events[:limit]

            return events

    def get_current_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get current capacity summary for all monitored components.

        Returns:
            Dictionary mapping component name to summary dict with:
            - current_capacity_bytes
            - current_used_bytes
            - current_utilization
            - snapshot_count
        """
        with self._lock:
            summary = {}
            for name, stats_getter in self._components.items():
                if self._history[name]:
                    latest = self._history[name][-1]
                    summary[name] = {
                        "current_capacity_bytes": latest.capacity_bytes,
                        "current_used_bytes": latest.used_bytes,
                        "current_utilization": latest.utilization,
                        "snapshot_count": len(self._history[name])
                    }
                else:
                    # No history yet — read live stats
                    try:
                        info = stats_getter()
                        summary[name] = {
                            "current_capacity_bytes": info.total_bytes,
                            "current_used_bytes": info.used_bytes,
                            "current_utilization": info.utilization,
                            "snapshot_count": 0
                        }
                    except Exception:
                        continue
            return summary

    def compute_trends(
        self,
        component_name: str,
        window_seconds: float = 60.0
    ) -> Dict[str, float]:
        """Compute memory usage trends for a component.

        Args:
            component_name: Component to analyze
            window_seconds: Time window for trend calculation

        Returns:
            Dictionary with:
            - growth_rate: bytes per second
            - volatility: standard deviation of utilization
        """
        with self._lock:
            history = self._history.get(component_name, [])
            if len(history) < 2:
                return {"growth_rate": 0.0, "volatility": 0.0}

            now = datetime.now()
            recent = [
                s for s in history
                if (now - s.timestamp).total_seconds() <= window_seconds
            ]

            if len(recent) < 2:
                return {"growth_rate": 0.0, "volatility": 0.0}

            recent = list(reversed(recent))
            first = recent[0]
            last = recent[-1]

            time_diff = (last.timestamp - first.timestamp).total_seconds()
            if time_diff > 0:
                growth_rate = (last.used_bytes - first.used_bytes) / time_diff
            else:
                growth_rate = 0.0

            utilizations = [s.utilization for s in recent]
            mean_util = sum(utilizations) / len(utilizations)
            variance = sum((u - mean_util) ** 2 for u in utilizations) / len(utilizations)
            volatility = variance ** 0.5

            return {
                "growth_rate": growth_rate,
                "volatility": volatility
            }

    def clear_history(self, component_name: Optional[str] = None) -> None:
        """Clear history for a component or all components.

        Args:
            component_name: Component to clear, or None for all
        """
        with self._lock:
            if component_name:
                self._history.pop(component_name, None)
            else:
                self._history.clear()

    # =========================================================================
    # ServingInfo collection (parallel to memory collection)
    # =========================================================================

    def register_serving_getter(self, name: str, getter: Callable[[], ServingInfo]) -> None:
        """Register a ServingInfo getter for a component.

        Args:
            name: Component name
            getter: Callable that returns current ServingInfo
        """
        with self._lock:
            self._serving_getters[name] = getter

    def unregister_serving_getter(self, name: str) -> None:
        """Unregister a ServingInfo getter.

        Args:
            name: Component name
        """
        with self._lock:
            self._serving_getters.pop(name, None)
            self._serving_prev.pop(name, None)
            self._serving_history.pop(name, None)
            if name not in self._components:
                self._last_activity_mono.pop(name, None)
                self._idle_components.pop(name, None)

    def set_serving_logger(self, logger: Any) -> None:
        """Set the ServingStatsLogger for writing snapshots to JSONL.

        Args:
            logger: ServingStatsLogger instance (or None to disable)
        """
        with self._lock:
            self._serving_logger = logger

    def get_serving_logger(self) -> Optional[Any]:
        """Get the current ServingStatsLogger instance."""
        with self._lock:
            return self._serving_logger

    def record_serving_stats(self) -> None:
        """Record current serving stats for all registered components.

        Reads ServingInfo from each component's getter, computes rates by
        diffing against the previous snapshot, and appends ServingSnapshot
        to history. If a serving_logger is set, also writes the snapshot —
        unless the component is currently in the idle window (no
        arrivals/completions/pending work for `_idle_pause_s` seconds), in
        which case the JSONL write is skipped to reduce log volume.
        """
        with self._lock:
            for name, getter in self._serving_getters.items():
                try:
                    info = getter()
                    now = datetime.now()
                    now_mono = time.monotonic()

                    # Compute rates by diffing against previous snapshot
                    prev = self._serving_prev.get(name)
                    if prev is not None and prev.is_active and info.is_active:
                        rates = info.compute_rates(prev)
                        snapshot = ServingSnapshot(
                            timestamp=now,
                            component_name=name,
                            arrival_rate_rps=rates["arrival_rate_rps"],
                            throughput_rps=rates["throughput_rps"],
                            batch_rate_bps=rates["batch_rate_bps"],
                            avg_batch_latency_us=info.last_batch_latency_us,
                            arrival_count=info.arrival_count,
                            completion_count=info.completion_count,
                            pending_count=info.pending_count,
                            batch_count=info.batch_count,
                            last_update_ts_us=info.last_update_ts_us,
                        )
                    else:
                        # First sample or inactive component: rates are zero
                        snapshot = ServingSnapshot(
                            timestamp=now,
                            component_name=name,
                            avg_batch_latency_us=info.last_batch_latency_us,
                            arrival_count=info.arrival_count,
                            completion_count=info.completion_count,
                            pending_count=info.pending_count,
                            batch_count=info.batch_count,
                            last_update_ts_us=info.last_update_ts_us,
                        )

                    # Update idle state from arrival/completion/pending deltas.
                    # Done BEFORE storing self._serving_prev so the comparison
                    # is against the previous tick's snapshot.
                    is_active = self._component_is_active_now(prev, info)
                    was_idle = self._idle_components.get(name, False)
                    if is_active:
                        self._last_activity_mono[name] = now_mono
                        if was_idle:
                            logger.info(
                                "[OBS] component '%s' activity resumed, "
                                "JSONL records enabled",
                                name,
                            )
                            self._idle_components[name] = False
                    else:
                        # Seed the activity timestamp on the very first tick so
                        # a brand-new component does not flip into idle on the
                        # next tick (it has not had a chance to be observed
                        # active yet).
                        self._last_activity_mono.setdefault(name, now_mono)
                        idle_for = now_mono - self._last_activity_mono[name]
                        if (
                            self._idle_pause_s > 0.0
                            and idle_for > self._idle_pause_s
                            and not was_idle
                        ):
                            logger.info(
                                "[OBS] component '%s' idle %.1fs — pausing "
                                "periodic JSONL records until next request",
                                name, idle_for,
                            )
                            self._idle_components[name] = True

                    self._serving_prev[name] = info
                    self._serving_history[name].append(snapshot)

                    if len(self._serving_history[name]) > self._history_limit:
                        self._serving_history[name] = (
                            self._serving_history[name][-self._history_limit:]
                        )

                    # Write to logger if configured AND component is not paused.
                    # First samples are always written (idle gate seeds on the
                    # first tick — `was_idle` is False, so this still writes).
                    if (
                        self._serving_logger is not None
                        and not self._is_component_paused(name)
                    ):
                        try:
                            self._serving_logger.write(snapshot)
                        except Exception:
                            logger.debug(
                                "Failed to write serving snapshot for '%s' to logger",
                                name, exc_info=True,
                            )
                except Exception:
                    continue

    def get_serving_history(
        self,
        component_name: str,
        since: Optional[datetime] = None,
        limit: Optional[int] = None,
    ) -> List[ServingSnapshot]:
        """Get serving stats history for a component.

        Args:
            component_name: Component name
            since: Only return snapshots after this time
            limit: Maximum number of snapshots (newest first)

        Returns:
            List of ServingSnapshot objects, newest first
        """
        with self._lock:
            history = self._serving_history.get(component_name, [])
            if since:
                history = [s for s in history if s.timestamp >= since]
            history = list(reversed(history))
            if limit:
                history = history[:limit]
            return history

    def get_current_serving_summary(self) -> Dict[str, Dict[str, Any]]:
        """Get current serving stats summary for all monitored components.

        Returns:
            Dictionary mapping component name to summary dict with:
            - arrival_rate_rps
            - throughput_rps
            - batch_rate_bps
            - avg_batch_latency_us
            - pending_count
            - snapshot_count
        """
        with self._lock:
            summary = {}
            for name in self._serving_getters:
                history = self._serving_history.get(name, [])
                if history:
                    latest = history[-1]
                    summary[name] = {
                        "arrival_rate_rps": latest.arrival_rate_rps,
                        "throughput_rps": latest.throughput_rps,
                        "batch_rate_bps": latest.batch_rate_bps,
                        "avg_batch_latency_us": latest.avg_batch_latency_us,
                        "pending_count": latest.pending_count,
                        "snapshot_count": len(history),
                    }
            return summary

    def clear_scaling_log(self) -> None:
        """Clear all scaling event logs."""
        with self._lock:
            self._scaling_log.clear()
