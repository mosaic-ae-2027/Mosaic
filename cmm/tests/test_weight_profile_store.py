from cmm.weight_profile import BudgetTransitionObservation
from cmm.weight_profile_store import (
    SharedWeightProfileStoreError,
    load_service_profile,
    load_transition_profile,
    write_service_profile,
    write_transition_profile,
)
from cmm.service_rate import CompletedWorkWindow
from gmm.types import BudgetDomain
import pytest


def test_transition_profile_round_trip_rebases_monotonic_order(tmp_path):
    domain = BudgetDomain(0, 100, discrete_points_bytes=(0, 100))
    rows = (
        BudgetTransitionObservation(0, 100, 0.2, 99_000, 0.25),
        BudgetTransitionObservation(100, 0, 0.1, 101_000),
    )
    write_transition_profile(
        tmp_path,
        component_instance_id="opaque",
        budget_domain=domain,
        observations=rows,
    )

    restored = load_transition_profile(
        tmp_path,
        component_instance_id="opaque",
        budget_domain=domain,
    )

    assert [(row.source_budget_bytes, row.target_budget_bytes) for row in restored] == [
        (0, 100),
        (100, 0),
    ]
    assert [row.finished_monotonic_ns for row in restored] == [1, 2]
    assert restored[0].shared_execution_stall_fraction == pytest.approx(0.25)
    assert restored[1].shared_execution_stall_fraction is None


def test_transition_profile_rejects_changed_budget_domain(tmp_path):
    write_transition_profile(
        tmp_path,
        component_instance_id="opaque",
        budget_domain=BudgetDomain(0, 100, quantum_bytes=10),
        observations=(),
    )
    with pytest.raises(SharedWeightProfileStoreError, match="domain mismatch"):
        load_transition_profile(
            tmp_path,
            component_instance_id="opaque",
            budget_domain=BudgetDomain(0, 200, quantum_bytes=10),
        )


def test_service_profile_round_trip_preserves_rate_and_rebases_clocks(tmp_path):
    domain = BudgetDomain(0, 100, discrete_points_bytes=(0, 100))
    windows = {
        0: (
            CompletedWorkWindow(10, 1_000_000_010, 2.0),
            CompletedWorkWindow(2_000_000_010, 2_500_000_010, 3.0),
        ),
        100: (CompletedWorkWindow(20, 250_000_020, 1.0),),
    }
    write_service_profile(
        tmp_path,
        component_instance_id="opaque",
        budget_domain=domain,
        observations=windows,
    )

    restored = load_service_profile(
        tmp_path,
        component_instance_id="opaque",
        budget_domain=domain,
    )

    assert [row.rate for row in restored[0]] == pytest.approx([2.0, 6.0])
    assert [row.rate for row in restored[100]] == pytest.approx([4.0])
    assert restored[0][1].started_at_monotonic_ns >= (
        restored[0][0].finished_at_monotonic_ns
    )
