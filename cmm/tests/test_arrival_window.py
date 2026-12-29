import pytest

from cmm.arrival_window import NextCallArrivalWindow


def test_no_timing_evidence_preserves_the_next_frontier():
    model = NextCallArrivalWindow(30.0)
    assert model.observe(observed_ns=1, announced_calls=0, waiting_roots=100) == (1, 0)


def test_waiting_live_roots_reduce_imminence_without_certifying_exit():
    model = NextCallArrivalWindow(30.0)
    model.observe(observed_ns=1, announced_calls=0, waiting_roots=100)
    mean, std = model.observe(
        observed_ns=30_000_000_001, announced_calls=0, waiting_roots=100
    )
    assert 0 < mean < 0.02
    assert std > 0


def test_arrival_burst_raises_probability_and_idle_exposure_adapts_it_back():
    model = NextCallArrivalWindow(30.0)
    model.observe(observed_ns=1, announced_calls=0, waiting_roots=100)
    quiet, _ = model.observe(
        observed_ns=30_000_000_001, announced_calls=0, waiting_roots=100
    )
    burst, _ = model.observe(
        observed_ns=33_000_000_001, announced_calls=100, waiting_roots=100
    )
    idle, _ = model.observe(
        observed_ns=180_000_000_001, announced_calls=100, waiting_roots=100
    )
    assert burst > 0.5 > idle > 0
    assert burst > quiet


@pytest.mark.parametrize("timestamp,calls", [(1, 10), (2, 9)])
def test_regressing_observations_are_rejected(timestamp, calls):
    model = NextCallArrivalWindow(30.0)
    model.observe(observed_ns=1, announced_calls=10, waiting_roots=1)
    with pytest.raises(ValueError, match="monotonic"):
        model.observe(observed_ns=timestamp, announced_calls=calls, waiting_roots=1)
