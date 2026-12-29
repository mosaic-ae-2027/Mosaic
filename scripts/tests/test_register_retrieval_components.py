import importlib.util
from pathlib import Path

import pytest

from gmm.types import BudgetDomain
from kvcached.cmm_adapter.domain import CapturedKVCachedBudgetDomain


_PATH = Path(__file__).resolve().parents[1] / "register_retrieval_components.py"
_SPEC = importlib.util.spec_from_file_location("register_retrieval_components", _PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
assert _SPEC.loader is not None
_SPEC.loader.exec_module(_MODULE)


def test_registration_adds_execution_domain_without_component_policy(monkeypatch):
    monkeypatch.setattr(_MODULE, "read_embedder_domain", lambda _device: (0, 100))
    monkeypatch.setattr(_MODULE, "read_faiss_domain", lambda _devices: (0, 200, 10))
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=96,
        physical_epoch="epoch",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )

    specs = _MODULE.registration_specs(
        device_ids=(0,),
        embedder_device_id=0,
        embedder_name="embedder",
        index_name="vector-index",
        execution_domain=captured,
        execution_ipc_name="execution-ipc",
        execution_device_ids=(0,),
        execution_tp_size=1,
    )

    assert [row["name"] for row in specs] == [
        "execution",
        "embedder",
        "vector-index",
    ]
    execution = specs[0]
    assert execution["ipc_config"]["params"]["budget_quantum_bytes"] == 16
    assert execution["memory_config"] == {
        "priority_tier": 2,
        "preemption_enabled": True,
        "min_guarantee": 16,
        "max_limit": 96,
    }
    assert "model" not in str(execution).lower()
    assert "page" not in str(execution).lower()


def test_execution_bootstrap_preserves_current_aligned_budget(monkeypatch):
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=65,
        physical_epoch="epoch",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )
    committed = {}

    class _Command:
        command_digest = "command"
        budget_generation = 2

    monkeypatch.setattr(_MODULE, "read_budget_command", lambda _ipc: None)
    monkeypatch.setattr(_MODULE, "read_budget_terminal", lambda _ipc: {
        "command_digest": "command",
        "terminal_status": "CONVERGED",
        "strong_terminal": True,
        "requested_total_bytes": committed.get("target", -1),
        "applied_budget_generation": 1,
    } if committed else None)

    def commit(_ipc, **kwargs):
        committed["target"] = kwargs["requested_total_bytes"]
        return _Command()

    monkeypatch.setattr(_MODULE, "commit_budget_command", commit)

    _MODULE.bootstrap_execution_budget(
        captured,
        ipc_name="execution-ipc",
        timeout_seconds=1.0,
    )

    assert committed["target"] == 64


def test_execution_bootstrap_advances_past_stale_unapplied_command(monkeypatch):
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=96,
        physical_epoch="new-boot",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )
    committed = {}

    class _OldCommand:
        budget_generation = 3

    class _NewCommand:
        command_digest = "new-command"
        budget_generation = 4

    monkeypatch.setattr(
        _MODULE, "read_budget_command", lambda _ipc: _OldCommand()
    )

    def terminal(_ipc):
        if committed:
            return {
                "command_digest": "new-command",
                "terminal_status": "CONVERGED",
                "strong_terminal": True,
                "requested_total_bytes": committed["target"],
                "applied_budget_generation": committed["generation"],
                "budget_generation": committed["generation"],
            }
        return {
            "command_digest": "old-command",
            "terminal_status": "WAITING_FOR_TARGET_BINDING",
            "strong_terminal": False,
            "requested_total_bytes": 128,
            "applied_budget_generation": 0,
            "budget_generation": 3,
        }

    monkeypatch.setattr(_MODULE, "read_budget_terminal", terminal)

    def commit(_ipc, **kwargs):
        committed["target"] = kwargs["requested_total_bytes"]
        committed["generation"] = kwargs["budget_generation"]
        return _NewCommand()

    monkeypatch.setattr(_MODULE, "commit_budget_command", commit)

    _MODULE.bootstrap_execution_budget(
        captured,
        ipc_name="execution-ipc",
        timeout_seconds=1.0,
    )

    assert committed == {"target": 96, "generation": 4}


def test_execution_bootstrap_retries_one_superseded_startup_command(monkeypatch):
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=96,
        physical_epoch="new-boot",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )
    generations = []

    class _Command:
        def __init__(self, generation):
            self.budget_generation = generation
            self.command_digest = f"command-{generation}"

    monkeypatch.setattr(_MODULE, "read_budget_command", lambda _ipc: None)

    def terminal(_ipc):
        if not generations:
            return None
        generation = generations[-1]
        if len(generations) == 1:
            return {
                "command_digest": f"command-{generation}",
                "terminal_status": "FAILED",
                "strong_terminal": True,
                "reason": "SINGLE_FLIGHT_COMMAND_SUPERSEDED",
                "requested_total_bytes": 96,
                "applied_budget_generation": 0,
                "budget_generation": generation,
            }
        return {
            "command_digest": f"command-{generation}",
            "terminal_status": "CONVERGED",
            "strong_terminal": True,
            "requested_total_bytes": 96,
            "applied_budget_generation": generation,
            "budget_generation": generation,
        }

    monkeypatch.setattr(_MODULE, "read_budget_terminal", terminal)

    def commit(_ipc, **kwargs):
        generations.append(kwargs["budget_generation"])
        return _Command(generations[-1])

    monkeypatch.setattr(_MODULE, "commit_budget_command", commit)

    result = _MODULE.bootstrap_execution_budget(
        captured,
        ipc_name="execution-ipc",
        timeout_seconds=1.0,
    )

    assert generations == [1, 2]
    assert result["terminal_status"] == "CONVERGED"


def test_pool_derived_execution_budget_uses_only_published_byte_domain():
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=96,
        physical_epoch="epoch",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )

    target = _MODULE.aligned_execution_budget(
        captured,
        pool_budget_bytes=100,
        peer_budget_bytes=(0, 31),
    )

    assert target == 64


def test_pool_receiver_endpoint_requires_representable_global_target(monkeypatch):
    monkeypatch.setattr(_MODULE, "read_embedder_domain", lambda _device: (0, 100))
    monkeypatch.setattr(_MODULE, "read_faiss_domain", lambda _devices: (10, 200, 10))
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=96,
        physical_epoch="epoch",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )
    specs = _MODULE.registration_specs(
        device_ids=(0,),
        embedder_device_id=0,
        embedder_name="embedder",
        index_name="vector-index",
        execution_domain=captured,
        execution_ipc_name="execution-ipc",
        execution_device_ids=(0,),
    )

    result = _MODULE.validate_pool_receiver_endpoint(
        specs,
        receiver_component_id="execution",
        pool_budget_bytes=100,
    )
    assert result["required_maximum_bytes"] == 90
    assert result["published_maximum_bytes"] == 96
    assert result["representable"] is True

    with pytest.raises(ValueError, match="truncates the intended global endpoint"):
        _MODULE.validate_pool_receiver_endpoint(
            specs,
            receiver_component_id="execution",
            pool_budget_bytes=120,
        )


def test_pool_derived_execution_budget_rejects_unsatisfied_minimum():
    captured = CapturedKVCachedBudgetDomain(
        component_instance_id="execution",
        source_budget_bytes=96,
        physical_epoch="epoch",
        domain=BudgetDomain(16, 96, quantum_bytes=16),
    )

    try:
        _MODULE.aligned_execution_budget(
            captured,
            pool_budget_bytes=40,
            peer_budget_bytes=(16, 16),
        )
    except ValueError as exc:
        assert "minimum" in str(exc)
    else:
        raise AssertionError("unsatisfied execution minimum was accepted")
