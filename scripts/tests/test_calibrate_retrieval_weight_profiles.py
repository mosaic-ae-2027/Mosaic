from scripts.calibrate_retrieval_weight_profiles import (
    _actual_budget,
    _desired_budget,
    apply_allocation,
    representative_allocations,
    validate_discrete_endpoint_support,
)
from cmm.transition_profile import BudgetTransitionObservation
from gmm.types import BudgetDomain


def test_representative_allocations_follow_domains_and_pool_cap():
    domains = {
        "dense": BudgetDomain(
            minimum_bytes=0,
            maximum_bytes=1_120,
            discrete_points_bytes=(0, 1_120),
        ),
        "sparse": BudgetDomain(
            minimum_bytes=0,
            maximum_bytes=85_000,
            quantum_bytes=64,
        ),
    }

    rows = representative_allocations(domains, pool_budget_bytes=11_589)

    assert rows
    assert all(sum(row.values()) <= 11_589 for row in rows)
    assert all(domains[name].contains(value) for row in rows for name, value in row.items())
    assert any(row["dense"] == 0 for row in rows)
    assert any(row["dense"] == 1_120 for row in rows)
    assert max(row["sparse"] for row in rows if row["dense"] == 0) == 11_584
    assert max(row["sparse"] for row in rows if row["dense"] == 1_120) == 10_432


class _BudgetClient:
    def __init__(self):
        self.budgets = {"donor": 500, "receiver": 100}
        self.actions = []

    def get_memory_stats(self, component):
        value = self.budgets[component]
        return {
            "total_bytes": value,
            "actual_budget_bytes": value,
            "desired_budget_bytes": value,
            "used_bytes": 0,
            "prealloc_bytes": 0,
        }

    def set_memory_budget(self, component, budget_bytes):
        self.actions.append((component, budget_bytes))
        self.budgets[component] = budget_bytes
        return {"success": True}


def test_calibration_allocation_is_donor_first():
    client = _BudgetClient()

    observed = apply_allocation(
        client,
        {"receiver": 200, "donor": 400},
        timeout_seconds=1.0,
    )

    assert client.actions == [("donor", 400), ("receiver", 200)]
    assert set(observed) == {"donor", "receiver"}


def test_calibration_uses_symmetric_per_device_budget_not_device_sum():
    stats = {
        "total_bytes": 100,
        "desired_budget_bytes": 400,
        "actual_budget_bytes": 400,
        "allocation_desired_budget_bytes": 100,
        "allocation_actual_budget_bytes": 100,
    }

    actual = _actual_budget(stats)
    assert actual == 100
    assert _desired_budget(stats, actual) == 100


def test_discrete_residency_validation_requires_both_service_and_transition_modes():
    domain = BudgetDomain(
        minimum_bytes=0,
        maximum_bytes=100,
        discrete_points_bytes=(0, 100),
    )
    transitions = (
        BudgetTransitionObservation(0, 100, 0.2, 1),
        BudgetTransitionObservation(0, 100, 0.3, 2),
        BudgetTransitionObservation(100, 0, 0.1, 3),
        BudgetTransitionObservation(100, 0, 0.2, 4),
    )

    result = validate_discrete_endpoint_support(
        domains={"weight": domain},
        estimates={
            "weight": {
                "0": {"sample_count": 4, "expected_rate": 2.0},
                "100": {"sample_count": 4, "expected_rate": 20.0},
            }
        },
        transition_rows={"weight": transitions},
        minimum_rate_samples={"weight": 4},
        minimum_transition_observations={"weight": 2},
    )

    assert result["weight"]["complete"] is True


def test_discrete_residency_validation_rejects_missing_cpu_rate():
    domain = BudgetDomain(0, 100, discrete_points_bytes=(0, 100))

    import pytest

    with pytest.raises(RuntimeError, match="missing_service=\\[0\\]"):
        validate_discrete_endpoint_support(
            domains={"weight": domain},
            estimates={
                "weight": {
                    "0": {"sample_count": 0, "expected_rate": None},
                    "100": {"sample_count": 4, "expected_rate": 20.0},
                }
            },
            transition_rows={
                "weight": (
                    BudgetTransitionObservation(0, 100, 0.2, 1),
                    BudgetTransitionObservation(100, 0, 0.2, 2),
                )
            },
            minimum_rate_samples={"weight": 4},
            minimum_transition_observations={"weight": 1},
        )


def test_calibration_rejects_equal_capacity_without_native_effect_proof():
    import pytest
    class MissingEffectClient(_BudgetClient):
        def set_memory_budget(self, component, budget_bytes):
            super().set_memory_budget(component, budget_bytes)
            return {"success": True, "operation_state": "CONVERGED", "effect_receipt_required": True}
    with pytest.raises(RuntimeError, match="effect receipt missing"):
        apply_allocation(MissingEffectClient(), {"donor": 400}, timeout_seconds=1)


def test_calibration_rejects_uncertain_operation_even_when_capacity_matches():
    import pytest
    class UncertainClient(_BudgetClient):
        def set_memory_budget(self, component, budget_bytes):
            super().set_memory_budget(component, budget_bytes)
            return {"success": False, "operation_state": "UNKNOWN", "effect_receipt_required": True}
    with pytest.raises(RuntimeError, match="failed or is uncertain"):
        apply_allocation(UncertainClient(), {"donor": 400}, timeout_seconds=1)
