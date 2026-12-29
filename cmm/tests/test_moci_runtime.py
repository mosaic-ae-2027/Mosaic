from cmm.gmm_rpc_connector import GMMRPCConnector
from cmm.moci_runtime import MOCIProviderRuntimeAdapter
from cmm.weight_runtime import SharedWeightCMMRuntime, SharedWeightRuntimeConfig


class _Client:
    def __init__(self):
        self.budget = 100

    def get_budget_domain(self, component):
        assert component == "opaque"
        return {
            "minimum_bytes": 0,
            "maximum_bytes": 100,
            "quantum_bytes": 1,
            "discrete_points_bytes": [0, 100],
        }

    def get_memory_stats(self, component):
        assert component == "opaque"
        return {
            "total_bytes": self.budget,
            "desired_budget_bytes": self.budget,
            "actual_budget_bytes": self.budget,
            "used_bytes": self.budget,
            "prealloc_bytes": 0,
        }

    def get_serving_info(self, component):
        assert component == "opaque"
        return {
            "arrival_count": 0,
            "completion_count": 0,
            "pending_count": 0,
            "last_update_ts_us": 1,
        }

    def set_memory_budget(self, component, budget):
        assert component == "opaque"
        self.budget = int(budget)
        return {"success": True, "converged": True}


class _RejectingClient(_Client):
    def set_memory_budget(self, component, budget):
        assert component == "opaque"
        return {"success": False, "converged": False}


class _SwitchableClient(_Client):
    def __init__(self):
        super().__init__()
        self.reject = False

    def set_memory_budget(self, component, budget):
        if self.reject:
            return {"success": False, "converged": False}
        return super().set_memory_budget(component, budget)


class _AsyncClient(_Client):
    def __init__(self):
        super().__init__()
        self.desired = self.budget
        self.polls = 0

    def set_memory_budget(self, component, budget):
        assert component == "opaque"
        self.desired = int(budget)
        self.polls = 0
        return {"success": True, "converged": False}

    def get_memory_stats(self, component):
        assert component == "opaque"
        self.polls += 1
        if self.polls >= 2:
            self.budget = self.desired
        return {
            "total_bytes": self.desired,
            "desired_budget_bytes": self.desired,
            "actual_budget_bytes": self.budget,
            "used_bytes": self.budget,
            "prealloc_bytes": 0,
        }


def _runtime(client):
    return SharedWeightCMMRuntime(
        connector=GMMRPCConnector(client, "opaque"),
        weight_demand_reader=lambda: {
            "schema_version": "ams.weight-demand-summary.v1",
            "active_call_count": 0,
            "active_root_count": 0,
        },
        program_demand_reader=lambda: {
            "schema_version": "ams.component-demand-summary.v1",
            "component_instance_id": "opaque",
            "semantic_generation": 0,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "announced_call_count": 0,
            "completed_call_count": 0,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        },
        config=SharedWeightRuntimeConfig(
            physical_rate_lower=0.1,
            physical_rate_upper=10.0,
            service_horizon_seconds=30.0,
            cold_setup_upper_seconds=1.0,
            cold_unit_upper_seconds=1.0,
            minimum_rate_samples=1,
        ),
    )


def test_moci_adapter_closes_zero_budget_and_persists_strong_terminal(tmp_path):
    client = _Client()
    runtime = _runtime(client)
    adapter = MOCIProviderRuntimeAdapter(
        client=client,
        providers=(runtime,),
        journal_directory=tmp_path,
        terminal_timeout_seconds=1.0,
        poll_interval_seconds=0.001,
    )
    binding = adapter.capture_transition_bindings({"opaque": 0})["opaque"]
    assert binding.source_budget_bytes == 100
    assert binding.target_budget_bytes == 0
    assert len(binding.action_certificate) == 64

    command = adapter.commit_budget("opaque", 0, 1, "decision")
    terminal = adapter.wait_budget("opaque", command)

    assert terminal["strong_terminal"] is True
    assert terminal["physical_state"]["applied_total_bytes"] == 0
    assert adapter.read_existing_command("opaque") == command
    assert adapter.read_existing_terminal("opaque") == terminal
    next_binding = adapter.capture_transition_bindings({"opaque": 100})["opaque"]
    assert next_binding.source_budget_bytes == 0
    assert next_binding.budget_generation == 1


def test_definitive_commit_failure_does_not_poison_action_journal(tmp_path):
    client = _RejectingClient()
    runtime = _runtime(client)
    adapter = MOCIProviderRuntimeAdapter(
        client=client,
        providers=(runtime,),
        journal_directory=tmp_path,
        terminal_timeout_seconds=1.0,
        poll_interval_seconds=0.001,
    )

    import pytest

    with pytest.raises(Exception, match="was rejected"):
        adapter.commit_budget("opaque", 0, 1, "decision")

    assert adapter.read_existing_command("opaque") is None
    assert adapter.capture_transition_bindings({"opaque": 0})["opaque"].budget_generation == 0


def test_failed_next_generation_restores_last_converged_journal(tmp_path):
    client = _SwitchableClient()
    runtime = _runtime(client)
    adapter = MOCIProviderRuntimeAdapter(
        client=client,
        providers=(runtime,),
        journal_directory=tmp_path,
        terminal_timeout_seconds=1.0,
        poll_interval_seconds=0.001,
    )
    first_command = adapter.commit_budget("opaque", 0, 1, "first")
    first_terminal = adapter.wait_budget("opaque", first_command)

    client.reject = True
    import pytest

    with pytest.raises(Exception, match="was rejected"):
        adapter.commit_budget("opaque", 100, 2, "second")

    assert adapter.read_existing_command("opaque") == first_command
    assert adapter.read_existing_terminal("opaque") == first_terminal
    binding = adapter.capture_transition_bindings({"opaque": 100})["opaque"]
    assert binding.budget_generation == 1


def test_strong_terminal_waits_for_component_owned_readiness(tmp_path):
    client = _Client()
    runtime = _runtime(client)
    calls = []

    def ready(target):
        calls.append(target)
        return len(calls) >= 2

    adapter = MOCIProviderRuntimeAdapter(
        client=client,
        providers=(runtime,),
        journal_directory=tmp_path,
        readiness_probes={"opaque": ready},
        terminal_timeout_seconds=1.0,
        poll_interval_seconds=0.001,
    )
    command = adapter.commit_budget("opaque", 0, 1, "decision")
    terminal = adapter.wait_budget("opaque", command)
    assert terminal["strong_terminal"] is True
    assert calls == [0, 0]


def test_accepted_async_commit_waits_for_strong_terminal(tmp_path):
    client = _AsyncClient()
    runtime = _runtime(client)
    adapter = MOCIProviderRuntimeAdapter(
        client=client,
        providers=(runtime,),
        journal_directory=tmp_path,
        terminal_timeout_seconds=1.0,
        poll_interval_seconds=0.001,
    )

    command = adapter.commit_budget("opaque", 0, 1, "decision")
    assert adapter.read_existing_command("opaque") == command
    terminal = adapter.wait_budget("opaque", command)

    assert terminal["strong_terminal"] is True
    assert terminal["physical_state"]["applied_total_bytes"] == 0


class _OperationClient(_Client):
    """Use the production RPC operation registry with a deterministic component."""
    def __init__(self):
        from types import SimpleNamespace
        from gmm.server.rpc import JSONRPCServer
        super().__init__()
        self.connector = SimpleNamespace(supports_atomic_budget_effect=True,
                                         budget_state_uncertain=False)
        self.server = JSONRPCServer(self)
        self.mutations = 0
        self.drop_reply = False
        self.fail_once = False
        self.omit_receipt = False

    def get_component(self, component):
        assert component == "opaque"
        return self

    def set_component_budget_with_effect_receipt(self, component, budget):
        from orchestration.io import canonical_digest
        self.mutations += 1
        if self.fail_once:
            self.fail_once = False
            return False, None
        self.budget = int(budget)
        body = {
            "schema_version": "gmm.component-budget-effect-receipt.v1",
            "terminal_class": "EFFECT_READY", "component_instance_id": component,
            "requested_total_bytes": int(budget),
            "opaque_effect_receipt_digest": "a" * 64,
            "observed_at_monotonic_ns": 123,
        }
        return True, None if self.omit_receipt else {**body, "receipt_digest": canonical_digest(body)}

    def set_memory_budget(self, component, budget, *, operation_id=None, retry_failed=False):
        result = self.server._set_memory_budget(component, budget, operation_id, retry_failed)
        if self.drop_reply:
            self.drop_reply = False
            raise TimeoutError("reply lost after component completed")
        return result

    def get_budget_operation(self, component, operation_id):
        return self.server._get_budget_operation(component, operation_id)


def _operation_adapter(client, path):
    return MOCIProviderRuntimeAdapter(
        client=client, providers=(_runtime(client),), journal_directory=path,
        terminal_timeout_seconds=0.05, poll_interval_seconds=0.001,
    )


def test_moci_queries_lost_rpc_reply_without_repeating_mutation(tmp_path):
    client = _OperationClient()
    client.drop_reply = True
    adapter = _operation_adapter(client, tmp_path)
    command = adapter.commit_budget("opaque", 0, 1, "lost-reply")
    terminal = adapter.wait_budget("opaque", command)
    assert client.mutations == 1
    assert terminal["terminal_class"] == "EFFECT_READY"
    assert terminal["component_effect_receipt"]["requested_total_bytes"] == 0
    assert adapter.capture_transition_bindings({"opaque": 100})["opaque"].budget_generation == 1


def test_moci_reconciles_command_before_capturing_next_generation(tmp_path):
    client = _OperationClient()
    adapter = _operation_adapter(client, tmp_path)
    command = adapter.commit_budget("opaque", 0, 1, "interrupted-before-wait")
    assert adapter.read_existing_terminal("opaque") is None
    restarted = _operation_adapter(client, tmp_path)
    binding = restarted.capture_transition_bindings({"opaque": 100})["opaque"]
    assert binding.source_budget_bytes == 0
    assert binding.budget_generation == 1
    assert restarted.read_existing_terminal("opaque")["command_digest"] == command["command_digest"]
    assert client.mutations == 1


def test_moci_retries_finished_failure_and_preserves_next_generation(tmp_path):
    client = _OperationClient()
    client.fail_once = True
    adapter = _operation_adapter(client, tmp_path)
    command = adapter.commit_budget("opaque", 0, 1, "failed-preparation")
    terminal = adapter.wait_budget("opaque", command)
    assert client.mutations == 2
    assert terminal["strong_terminal"] is True
    binding = adapter.capture_transition_bindings({"opaque": 100})["opaque"]
    assert binding.budget_generation == 1
    assert binding.source_budget_bytes == 0


def test_moci_exact_bytes_and_readiness_do_not_replace_native_receipt(tmp_path):
    import pytest
    client = _OperationClient()
    client.omit_receipt = True
    adapter = _operation_adapter(client, tmp_path)
    command = adapter.commit_budget("opaque", 0, 1, "missing-receipt")
    assert client.budget == 0
    with pytest.raises(Exception, match="native effect receipt missing"):
        adapter.wait_budget("opaque", command)
    assert adapter.read_existing_terminal("opaque") is None


def test_rpc_operation_id_deduplicates_and_rejects_changed_target():
    import pytest
    client = _OperationClient()
    first = client.set_memory_budget("opaque", 0, operation_id="same")
    assert client.set_memory_budget("opaque", 0, operation_id="same") == first
    assert client.mutations == 1
    with pytest.raises(ValueError, match="different component or budget"):
        client.set_memory_budget("opaque", 100, operation_id="same")
    assert client.mutations == 1


def test_rpc_unknown_blocks_new_target_and_accepts_late_native_receipt():
    client = _OperationClient()
    apply = client.set_component_budget_with_effect_receipt
    late = {}
    def ambiguous(component, budget):
        _, receipt = apply(component, budget)
        late['receipt'] = receipt
        client.connector.budget_state_uncertain = True
        return False, None
    client.set_component_budget_with_effect_receipt = ambiguous
    first = client.set_memory_budget('opaque', 0, operation_id='uncertain')
    assert first['operation_state'] == 'UNKNOWN'
    rejected = client.set_memory_budget('opaque', 100, operation_id='new-target')
    assert rejected['success'] is False
    assert client.mutations == 1
    client.connector.recover_pending_budget_effect = lambda: {
        'operation_state': 'CONVERGED', 'effect_receipt': late['receipt'],
    }
    observed = client.get_budget_operation('opaque', 'uncertain')
    assert observed['converged'] is True
    assert observed['effect_receipt']['requested_total_bytes'] == 0
    assert client.mutations == 1
