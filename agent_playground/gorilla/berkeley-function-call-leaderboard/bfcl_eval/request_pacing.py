import math
import random
import time
from typing import Optional


SUPPORTED_SUBMISSION_DISTRIBUTIONS = ("constant", "poisson")


class SubmissionPacer:
    """
    Pace task submission without affecting the execution-side concurrency cap.

    When RPS is unset, the pacer is disabled and callers can submit immediately.
    When enabled, the first submission is allowed immediately and later
    submissions are spaced according to the configured inter-arrival
    distribution.
    """

    def __init__(
        self,
        rps: Optional[float],
        distribution: str = "constant",
        rng: Optional[random.Random] = None,
    ):
        self.burst_mode = False
        if rps is None:
            self.enabled = False
            self.rps = None
            self.distribution = distribution
            self._rng = rng or random.Random()
            self._next_submit_at = 0.0
            return

        if math.isnan(rps):
            raise ValueError("`request_rps` must be a positive number, `inf`, or unset.")
        if math.isinf(rps):
            if rps < 0:
                raise ValueError(f"`request_rps` must be positive, got {rps}.")
            self.enabled = False
            self.burst_mode = True
            self.rps = rps
            self.distribution = distribution
            self._rng = rng or random.Random()
            self._next_submit_at = 0.0
            return

        if rps <= 0:
            raise ValueError(f"`request_rps` must be positive, got {rps}.")
        if distribution not in SUPPORTED_SUBMISSION_DISTRIBUTIONS:
            raise ValueError(
                "`request_distribution` must be one of "
                f"{SUPPORTED_SUBMISSION_DISTRIBUTIONS}, got '{distribution}'."
            )

        self.enabled = True
        self.rps = rps
        self.distribution = distribution
        self._rng = rng or random.Random()
        self._next_submit_at = 0.0

    def can_submit(self, now: Optional[float] = None) -> bool:
        if not self.enabled:
            return True
        if now is None:
            now = time.monotonic()
        return now >= self._next_submit_at

    def next_submit_delay(self, now: Optional[float] = None) -> float:
        if not self.enabled:
            return 0.0
        if now is None:
            now = time.monotonic()
        return max(0.0, self._next_submit_at - now)

    def on_submit(self, now: Optional[float] = None) -> None:
        if not self.enabled:
            return
        if now is None:
            now = time.monotonic()
        self._next_submit_at = now + self._sample_interval()

    def _sample_interval(self) -> float:
        if self.distribution == "constant":
            return 1.0 / self.rps
        if self.distribution == "poisson":
            return self._rng.expovariate(self.rps)
        raise ValueError(f"Unsupported distribution: {self.distribution}")
