"""
Health Monitor for component health tracking.

Monitors the health of registered components through periodic checks.
"""

import threading
import time
from datetime import datetime
from typing import Dict, Optional, Set

from ..registry import ComponentRegistry
from ..types import ComponentStatus


class HealthMonitor:
    """Monitors component health through periodic checks.

    Runs background thread to periodically check component health
    and track heartbeats.
    """

    def __init__(
        self,
        registry: ComponentRegistry,
        check_interval_seconds: float = 5.0,
        heartbeat_timeout_seconds: float = 30.0
    ):
        self._registry = registry
        self._check_interval = check_interval_seconds
        self._heartbeat_timeout = heartbeat_timeout_seconds
        self._monitored: Set[str] = set()
        self._last_heartbeat: Dict[str, datetime] = {}
        self._status_cache: Dict[str, ComponentStatus] = {}
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._lock = threading.RLock()
        self._stop_event = threading.Event()

    def add_component(self, component_name: str) -> None:
        """Add a component to health monitoring."""
        with self._lock:
            self._monitored.add(component_name)
            self._last_heartbeat[component_name] = datetime.now()

    def remove_component(self, component_name: str) -> None:
        """Remove a component from health monitoring."""
        with self._lock:
            self._monitored.discard(component_name)
            self._last_heartbeat.pop(component_name, None)
            self._status_cache.pop(component_name, None)

    def record_heartbeat(self, component_name: str) -> None:
        """Record a heartbeat from a component."""
        with self._lock:
            if component_name in self._monitored:
                self._last_heartbeat[component_name] = datetime.now()

    def get_status(self, component_name: str) -> Optional[ComponentStatus]:
        """Get cached status of a component."""
        with self._lock:
            return self._status_cache.get(component_name)

    def is_healthy(self, component_name: str) -> bool:
        """Check if a component is healthy based on heartbeats."""
        with self._lock:
            if component_name not in self._last_heartbeat:
                return False

            last_beat = self._last_heartbeat[component_name]
            elapsed = (datetime.now() - last_beat).total_seconds()

            return elapsed < self._heartbeat_timeout

    def start(self) -> None:
        """Start the health monitor background thread."""
        with self._lock:
            if self._running:
                return

            self._stop_event.clear()
            self._running = True
            self._thread = threading.Thread(
                target=self._monitor_loop,
                daemon=True,
                name="HealthMonitor"
            )
            self._thread.start()

    def stop(self) -> None:
        """Stop the health monitor background thread."""
        with self._lock:
            if not self._running:
                return

            self._stop_event.set()
            self._running = False

            if self._thread:
                self._thread.join(timeout=5.0)
                self._thread = None

    def _monitor_loop(self) -> None:
        """Main monitoring loop."""
        while not self._stop_event.is_set():
            try:
                self._check_all_components()
            except Exception:
                pass

            # Wait for next check interval
            self._stop_event.wait(self._check_interval)

    def _check_all_components(self) -> None:
        """Check health of all monitored components."""
        with self._lock:
            monitored = list(self._monitored)

        for name in monitored:
            try:
                handle = self._registry.get(name)
                status = handle.connector.get_status()

                with self._lock:
                    self._status_cache[name] = status
                    self._last_heartbeat[name] = datetime.now()
            except Exception as e:
                # Component is not responding
                with self._lock:
                    self._status_cache[name] = ComponentStatus(
                        name=name,
                        component_type=None,
                        state="unresponsive",
                        last_heartbeat=datetime.now(),
                        memory_used_bytes=0,
                        memory_total_bytes=0,
                        error_message=str(e)
                    )

    @property
    def is_running(self) -> bool:
        """Check if health monitor is running."""
        return self._running

    def get_all_statuses(self) -> Dict[str, ComponentStatus]:
        """Get all cached component statuses."""
        with self._lock:
            return dict(self._status_cache)
