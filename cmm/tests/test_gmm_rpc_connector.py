from cmm.gmm_rpc_connector import GMMRPCConnector


class _Client:
    def get_budget_domain(self, component):
        assert component == "c"
        return {
            "minimum_bytes": 10,
            "maximum_bytes": 30,
            "quantum_bytes": 10,
            "discrete_points_bytes": [],
        }

    def get_memory_stats(self, component):
        assert component == "c"
        return {"total_bytes": 20, "actual_budget_bytes": 20}

    def get_serving_info(self, component):
        assert component == "c"
        return {
            "serving_enabled": 1,
            "arrival_count": 7,
            "completion_count": 4,
            "pending_count": 2,
            "batch_count": 3,
            "last_batch_latency_us": 12_000,
            "last_update_ts_us": 100,
        }


def test_rpc_connector_exposes_only_portable_moci_state():
    connector = GMMRPCConnector(_Client(), "c")
    assert connector.get_budget_domain().contains(20)
    assert connector.get_current_budget() == 20
    serving = connector.get_serving_info()
    assert serving.in_flight_count == 3
    assert serving.batch_count == 3
    assert serving.last_batch_latency_us == 12_000
    assert not hasattr(connector, "component_type")


def test_rpc_connector_prefers_symmetric_per_device_allocation():
    class _SymmetricClient(_Client):
        def get_memory_stats(self, component):
            assert component == "c"
            return {
                "total_bytes": 20,
                "actual_budget_bytes": 80,
                "allocation_actual_budget_bytes": 20,
            }

    assert GMMRPCConnector(_SymmetricClient(), "c").get_current_budget() == 20
