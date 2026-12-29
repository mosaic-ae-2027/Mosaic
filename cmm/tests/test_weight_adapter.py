import pytest

from cmm.quote import PrivateInterval
from cmm.weight_adapter import SharedWeightCMMAdapter, SharedWeightCMMAdapterError
from cmm.weight_provider import SharedWeightRuntimeModel, SharedWeightTargetProfile
from gmm.testing.fakes import FakeAtomicConnector
from gmm.types import ComponentType, MemoryConfig, PriorityTier, ServingInfo


class _ServingAtomicConnector(FakeAtomicConnector):
    def __init__(self):
        super().__init__(
            "weight-cmm",
            ComponentType.CUSTOM,
            MemoryConfig(
                min_guarantee=0,
                max_limit=100,
                priority_tier=PriorityTier.NORMAL,
            ),
            None,
        )
        self.serving = ServingInfo(
            arrival_count=4,
            completion_count=1,
            pending_count=2,
            last_update_ts_us=1,
        )

    def get_serving_info(self):
        return self.serving


def _profile(_observation, _target):
    return SharedWeightTargetProfile(
        readiness_delay_seconds=PrivateInterval(0.0, 0.0),
        transition_seconds=PrivateInterval(0.0, 1.0),
    )


def _model():
    return SharedWeightRuntimeModel(
        component_instance_id="weight-cmm",
        budget_domain=_ServingAtomicConnector().get_budget_domain(),
        target_profile=_profile,
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        minimum_rate_samples=1,
    )


def test_adapter_lowers_moci_and_ams_without_component_identity() -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 2,
            "active_root_count": 2,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 4,
            "successor_root_count": 4,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )
    row = adapter.sample(
        observed_at_monotonic_ns=1_000,
    )
    assert row.outstanding_work == 3
    assert row.active_root_count == 2
    assert row.successor_root_mass == PrivateInterval(2.0, 2.0)
    assert adapter.get_budget_domain().discrete_points_bytes == (0, 100)


def test_adapter_does_not_double_count_roots_already_active_in_the_cmm() -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 4,
            "active_root_count": 4,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 4,
            "successor_root_count": 4,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )

    row = adapter.sample(observed_at_monotonic_ns=1_000)

    assert row.successor_root_mass == PrivateInterval(0.0, 0.0)


def test_adapter_rejects_private_ams_rows_on_global_path() -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "active_call_count": 1,
            "active_root_count": 1,
            "active_calls": [{"root_id": "secret"}],
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 1,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )
    with pytest.raises(SharedWeightCMMAdapterError, match="private AMS"):
        adapter.sample(
            observed_at_monotonic_ns=1_000,
        )


def test_adapter_lowers_live_route_through_causal_beta_posterior() -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "reachable_root_count": 4,
            "route_started_root_count": 12,
            "route_completed_root_count": 8,
            "route_hit_root_count": 8,
            "route_completed_hit_root_count": 8,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )

    row = adapter.sample(observed_at_monotonic_ns=1_000)

    assert 2.0 < row.successor_root_mass.lower < 4.0
    assert row.successor_root_mass.upper == 4.0
    assert row.successor_root_expected == pytest.approx(3.6)
    assert row.successor_root_uncertainty == pytest.approx(
        (4 * 9 * 1 * 14 / (10**2 * 11)) ** 0.5
    )


def test_adapter_learns_from_active_route_hits_without_waiting_for_exit() -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "reachable_root_count": 4,
            "route_started_root_count": 8,
            "route_completed_root_count": 0,
            "route_hit_root_count": 4,
            "route_completed_hit_root_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )

    row = adapter.sample(observed_at_monotonic_ns=1_000)

    assert row.program_completion_count == 4
    assert row.successor_root_mass.lower > 1.0
    assert row.successor_root_mass.upper == 4.0


def test_route_misses_affect_probability_but_not_work_per_hit_root() -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "reachable_root_count": 4,
            "route_started_root_count": 12,
            "route_completed_root_count": 10,
            "route_hit_root_count": 4,
            "route_completed_hit_root_count": 3,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )

    row = adapter.sample(observed_at_monotonic_ns=1_000)

    assert row.program_completion_count == 4
    assert row.successor_root_mass.upper < 4.0


@pytest.mark.parametrize("active_calls,materialized", [(4, 0), (80, 0), (80, 4)])
def test_adapter_prices_next_call_without_censoring_long_live_routes(
    active_calls, materialized,
) -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 0,
            "successor_root_count": materialized,
            "reachable_root_count": 4,
            "route_started_root_count": 8,
            "route_completed_root_count": 4,
            "route_hit_root_count": 8,
            "route_completed_hit_root_count": 4,
            # Completed roots made three calls each. Even live roots that
            # exceeded this mean still have a nonzero next-call probability.
            "active_hit_root_count": 4,
            "active_route_call_count": active_calls,
            "completed_route_call_count": 12,
            "completed_route_call_square_sum": 36,
            "route_lifetime_counters_present": True,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )

    row = adapter.sample(observed_at_monotonic_ns=1_000)

    assert row.program_completion_count == 4
    assert row.completed_program_work_count == 12
    alpha = 1 + active_calls + 12 - 8
    assert row.successor_is_next_call
    assert row.successor_root_expected == pytest.approx(
        materialized + (4 - materialized) * alpha / (alpha + 5)
    )
    assert 0 < row.successor_root_expected <= 4
    assert row.successor_root_mass.upper <= 4
    # No later stage may multiply this next-call frontier by lifetime again.
    adapter._model._successor_work_distribution = lambda **_: pytest.fail(
        "next-call frontier was expanded into an entire program lifetime"
    )
    adapter.quote_targets((0, 100), cut_monotonic_ns=1_001)
    later = adapter.sample(observed_at_monotonic_ns=30_000_001_000)
    assert later.successor_root_expected >= materialized
    if materialized < 4:
        assert later.successor_root_expected < row.successor_root_expected
    else:
        assert later.successor_root_expected == 4


@pytest.mark.parametrize("live_roots", [0, 4])
def test_only_exited_roots_have_certified_zero_future_work(live_roots) -> None:
    connector = _ServingAtomicConnector()
    adapter = SharedWeightCMMAdapter(
        connector=connector,
        runtime_model=_model(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "semantic_generation": 3,
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "weight-cmm",
            "semantic_generation": 9,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "reachable_root_count": live_roots,
            "route_started_root_count": 4 + live_roots,
            "route_completed_root_count": 4,
            "route_hit_root_count": 4 + live_roots,
            "route_completed_hit_root_count": 4,
            "active_hit_root_count": live_roots,
            "active_route_call_count": live_roots,
            "completed_route_call_count": 4,
            "completed_route_call_square_sum": 4,
            "route_lifetime_counters_present": True,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
    )

    row = adapter.sample(observed_at_monotonic_ns=1_000)

    assert row.successor_root_expected == pytest.approx(live_roots / 6)
    if not live_roots:
        assert row.successor_root_mass == PrivateInterval(0.0, 0.0)
