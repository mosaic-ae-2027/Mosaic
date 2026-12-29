"""Injectable monotonic clock for deterministic scheduling tests.

Scheduler strategies and the runtime executor read time through a ``Clock`` so
tests can drive them with a ``ManualClock`` and get reproducible decisions.
Production uses ``SystemClock`` (a thin wrapper over ``time.monotonic``), so
default behavior is unchanged.
"""

import time
from typing import Protocol, runtime_checkable


@runtime_checkable
class Clock(Protocol):
    """A monotonic time source (seconds, float)."""

    def monotonic(self) -> float:
        ...


class SystemClock:
    """Default clock backed by ``time.monotonic()``."""

    def monotonic(self) -> float:
        return time.monotonic()


class ManualClock:
    """Deterministic, manually-advanced clock for tests."""

    def __init__(self, start: float = 0.0):
        self._t = float(start)

    def monotonic(self) -> float:
        return self._t

    def advance(self, seconds: float) -> float:
        """Advance the clock by ``seconds`` and return the new time."""
        self._t += float(seconds)
        return self._t

    def set(self, seconds: float) -> None:
        """Set the clock to an absolute ``seconds`` value."""
        self._t = float(seconds)
