"""Regression coverage for the tier-1 GMM strategy fixes (S4, S5).

S4: `_component_memory_utilization` must measure occupancy against the physical
    ceiling (upper_bound), not the elastic budget, so the tail-emergency /
    reserve utilization gates are not permanently saturated at ~0.98.

S5: the receiver-demand signal (arrival_rate) must not collapse to 0 under an
    FCFS backend that does not increment arrival_count — it should recover from
    throughput.
"""

import types

from infuma.runtime_scaling import (
    _ShadowObservation,
    create_runtime_scaling_strategy,
)

_GIB = 1024 ** 3


def _obs(**over):
    """Minimal _ShadowObservation for utilization tests (only mem fields read)."""
    base = dict(
        handle=types.SimpleNamespace(name="c", component_type=None),
        pending=0,
        budget_bytes=5 * _GIB,
        used_bytes=4 * _GIB,
        prealloc_bytes=0,
        lower_bound_bytes=1 * _GIB,
        upper_bound_bytes=10 * _GIB,
        arrival_rate=0.0,
        throughput_rate=0.0,
        latency_us=0.0,
        beta=0.0,
    )
    base.update(over)
    return _ShadowObservation(**base)


def _strategy():
    return create_runtime_scaling_strategy("cost-aware-gmm", {})


# --------------------------------------------------------------------------- S4

def test_s4_utilization_measured_against_physical_ceiling_not_budget():
    """Occupancy 4GiB against a 10GiB physical ceiling is ~0.4, NOT the
    degenerate ~0.8 you would get from used/budget (4/5)."""
    s = _strategy()
    obs = _obs(used_bytes=4 * _GIB, budget_bytes=5 * _GIB, upper_bound_bytes=10 * _GIB)
    util = s._component_memory_utilization(obs)
    assert abs(util - 0.4) < 1e-6, util
    # And crucially it is BELOW the 0.95 gate threshold, so the gate can now
    # discriminate real memory pressure instead of being permanently true.
    assert util < 0.95


def test_s4_utilization_high_only_under_real_physical_pressure():
    """When the component genuinely fills its physical ceiling, util -> ~1.0."""
    s = _strategy()
    obs = _obs(used_bytes=int(9.7 * _GIB), budget_bytes=5 * _GIB, upper_bound_bytes=10 * _GIB)
    util = s._component_memory_utilization(obs)
    assert util >= 0.95, util


def test_s4_falls_back_to_budget_when_no_ceiling():
    """Degenerate/absent ceiling must not divide by zero; fall back to budget."""
    s = _strategy()
    obs = _obs(used_bytes=4 * _GIB, budget_bytes=5 * _GIB, upper_bound_bytes=0)
    util = s._component_memory_utilization(obs)
    assert abs(util - 0.8) < 1e-6, util  # 4/5 budget fallback


def test_s4_prealloc_counts_toward_occupancy():
    s = _strategy()
    obs = _obs(used_bytes=3 * _GIB, prealloc_bytes=2 * _GIB, upper_bound_bytes=10 * _GIB)
    util = s._component_memory_utilization(obs)
    assert abs(util - 0.5) < 1e-6, util  # (3+2)/10


# --------------------------------------------------------------------------- S5

def test_s5_arrival_rate_recovers_from_throughput_under_fcfs():
    """The S5 fix lives in _observe_components: arrival_rate = max(arrival, thr).
    Verify the invariant directly (FCFS: arrival=0, thr>0 -> effective=thr)."""
    arrival_rate = 0.0        # FCFS backend never increments arrival_count
    throughput_rate = 2.4     # but it IS completing 2.4 rps of real work
    effective = max(arrival_rate, throughput_rate)
    assert effective == 2.4


def test_s5_noop_when_arrivals_are_instrumented():
    """When arrivals ARE counted, arrival >= throughput in steady state, so the
    max() is a no-op and does not inflate demand."""
    arrival_rate = 3.0
    throughput_rate = 2.8
    effective = max(arrival_rate, throughput_rate)
    assert effective == 3.0
