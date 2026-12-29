"""CMM-private, constant-space forecast of next-call arrival within a horizon."""

from __future__ import annotations

import math


class NextCallArrivalWindow:
    """Estimate arrival hazard from calls and still-unrealized root exposure.

    Live waiting roots are censored exposure, not evidence of route exit.
    Exponentially weighted events/exposure use the decision horizon as their
    time scale. A Gamma-Poisson approximation with Jeffreys' half-event prior
    yields the predictive probability of at least one arrival within H:
        q = 1 - (exposure / (exposure + H)) ** (events + 1/2).
    This assumes exchangeable hazards, not known future execution times.
    """

    def __init__(self, horizon_seconds: float) -> None:
        if not math.isfinite(horizon_seconds) or horizon_seconds <= 0:
            raise ValueError("arrival horizon must be finite and positive")
        self._horizon = float(horizon_seconds)
        self._previous: tuple[int, int, float] | None = None
        self._events = 0.0
        self._exposure = 0.0

    def observe(
        self, *, observed_ns: int, announced_calls: int, waiting_roots: float
    ) -> tuple[float, float]:
        """Return probability mean/std; materialized work must bypass this."""
        previous = self._previous
        if observed_ns <= 0 or announced_calls < 0 or waiting_roots < 0:
            raise ValueError("invalid arrival observation")
        if previous is not None:
            before_ns, before_calls, before_roots = previous
            dt = (observed_ns - before_ns) / 1e9
            if dt <= 0 or announced_calls < before_calls:
                raise ValueError("arrival observations must be monotonic")
            decay = math.exp(-dt / self._horizon)
            exposure_seconds = -self._horizon * math.expm1(-dt / self._horizon)
            self._events = self._events * decay + (
                announced_calls - before_calls
            ) * exposure_seconds / dt
            self._exposure = self._exposure * decay + before_roots * exposure_seconds
        self._previous = (observed_ns, announced_calls, float(waiting_roots))
        if self._exposure <= 0.0:
            # No timing evidence: preserve the original next-call frontier.
            return 1.0, 0.0
        shape = self._events + 0.5
        log_survival = -shape * math.log1p(self._horizon / self._exposure)
        survival = math.exp(log_survival)
        second = math.exp(-shape * math.log1p(2 * self._horizon / self._exposure))
        return -math.expm1(log_survival), math.sqrt(max(0.0, second - survival**2))
