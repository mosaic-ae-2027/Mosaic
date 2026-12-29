from cmm.weight_runtime import SharedWeightCMMRuntime, SharedWeightRuntimeConfig
from cmm.weight_profile_store import load_service_profile
from gmm.testing.fakes import FakeAtomicConnector
from gmm.types import ComponentType, MemoryConfig, PriorityTier, ServingInfo


class _Connector(FakeAtomicConnector):
    def __init__(self, minimum_bytes=0):
        super().__init__(
            "opaque-cmm",
            ComponentType.CUSTOM,
            MemoryConfig(
                min_guarantee=minimum_bytes,
                max_limit=100,
                priority_tier=PriorityTier.NORMAL,
            ),
            None,
        )
        self.serving = ServingInfo(
            arrival_count=0,
            completion_count=0,
            pending_count=0,
            last_update_ts_us=1,
        )

    def get_serving_info(self):
        return self.serving


def _config():
    return SharedWeightRuntimeConfig(
        physical_rate_lower=0.1,
        physical_rate_upper=10.0,
        service_horizon_seconds=30.0,
        cold_setup_upper_seconds=1.0,
        cold_unit_upper_seconds=0.5,
        minimum_rate_samples=1,
    )


def test_runtime_composes_opaque_readers_and_common_provider():
    runtime = SharedWeightCMMRuntime(
        connector=_Connector(),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "opaque-cmm",
            "semantic_generation": 4,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
        config=_config(),
    )
    observed = runtime.sample(observed_at_monotonic_ns=1_000)
    cut = runtime.quote_targets((0, 100), cut_monotonic_ns=2_000)

    assert observed.semantic_epoch == 4
    assert cut.component_instance_id == "opaque-cmm"
    assert set(cut.certificates) == {0, 100}
    assert all(
        not hasattr(certificate.service_quote, "component_type")
        for certificate in cut.certificates.values()
    )


def test_default_service_floor_follows_live_budget_domain_minimum():
    runtime = SharedWeightCMMRuntime(
        connector=_Connector(minimum_bytes=20),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "opaque-cmm",
            "semantic_generation": 1,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
        config=_config(),
    )

    runtime.sample(observed_at_monotonic_ns=1_000)
    cut = runtime.quote_targets((20, 100), cut_monotonic_ns=2_000)

    assert runtime.get_minimum_service_budget_bytes() == 20
    assert all(
        certificate.service_quote.minimum_service_budget_bytes == 20
        for certificate in cut.certificates.values()
    )


def test_runtime_persists_new_causal_service_windows(tmp_path):
    connector = _Connector()
    # One completion cannot drain this original backlog, so its full wall
    # interval is an admissible capacity observation.
    connector.serving = ServingInfo(
        arrival_count=2,
        completion_count=0,
        pending_count=2,
        last_update_ts_us=1,
    )
    runtime = SharedWeightCMMRuntime(
        connector=connector,
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "opaque-cmm",
            "semantic_generation": 4,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
        config=_config(),
        profile_state_directory=tmp_path,
    )
    runtime.sample(observed_at_monotonic_ns=1_000)
    connector.serving = ServingInfo(
        arrival_count=2,
        completion_count=1,
        pending_count=1,
        last_update_ts_us=2,
    )
    runtime.sample(observed_at_monotonic_ns=1_000_001_000)

    restored = load_service_profile(
        tmp_path,
        component_instance_id="opaque-cmm",
        budget_domain=connector.get_budget_domain(),
    )

    assert len(restored[100]) == 1
    assert restored[100][0].completed_work_units == 1.0


def test_runtime_persists_sparse_single_batch_busy_time(tmp_path):
    connector = _Connector()
    runtime = SharedWeightCMMRuntime(
        connector=connector,
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "opaque-cmm",
            "semantic_generation": 4,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
        config=_config(),
        profile_state_directory=tmp_path,
    )
    runtime.sample(observed_at_monotonic_ns=1_000_000_000)
    connector.serving = ServingInfo(
        arrival_count=4,
        completion_count=4,
        pending_count=0,
        batch_count=1,
        last_batch_latency_us=100_000,
        last_update_ts_us=2,
    )
    runtime.sample(observed_at_monotonic_ns=2_000_000_000)

    restored = load_service_profile(
        tmp_path,
        component_instance_id="opaque-cmm",
        budget_domain=connector.get_budget_domain(),
    )

    assert len(restored[100]) == 1
    assert restored[100][0].completed_work_units == 4.0
    assert restored[100][0].exposure_seconds == 0.1
