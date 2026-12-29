"""Component-neutral conversion from service time to bounded root-flow debt."""

from __future__ import annotations

import math


def bounded_linear_root_flow_seconds(
    *,
    work: float,
    clear_seconds: float,
    horizon_seconds: float,
) -> float:
    """Return the area under a linearly draining anonymous-work backlog.

    ``work / clear_seconds`` is the observed aggregate service rate.  The
    returned value is ``integral_0^H unfinished_work(t) dt`` rather than the
    wall time at which the last item clears.  This is the common root-seconds
    numeraire used by the global allocator.  Native work units stay inside the
    CMM; adapters are responsible for supplying root-equivalent work.
    """

    work = float(work)
    clear = float(clear_seconds)
    horizon = float(horizon_seconds)
    if any(not math.isfinite(value) for value in (work, clear, horizon)):
        raise ValueError("root-flow inputs must be finite")
    if work < 0.0 or clear < 0.0 or horizon <= 0.0:
        raise ValueError("root-flow inputs are outside their valid domain")
    if work == 0.0 or clear == 0.0:
        return 0.0
    visible = min(clear, horizon)
    # Linear drain: W(t) = work * (1 - t / clear) until the queue clears.
    return work * (visible - visible * visible / (2.0 * clear))
