from __future__ import annotations

from types import SimpleNamespace

import pytest

from gmm.connectors.faiss_connector import FaissConnector
from gmm.types import ResizeStatus


def _connector():
    connector = object.__new__(FaissConnector)
    connector._component_name = "vector-index"
    connector._device_ids = [0, 1]
    connector._pool_controllers = {}
    connector._use_composite = False
    connector._ipc_config = None
    connector._budget_state_uncertain = False
    connector._last_uncertain_target_bytes = 0
    connector._last_uncertain_at = None
    connector._last_budget_effect_receipt = None
    return connector


def _response(params, *, state="EFFECT_READY", per_device=None):
    target = int(params["new_total_bytes"])
    devices = [0, 1]
    if per_device is None:
        per_device = {
            str(device): {
                "status": "SUCCESS",
                "actual_budget": target,
                "available_bytes": 0,
                "error": "",
            }
            for device in devices
        }
    return {
        "status": "success",
        "per_device": per_device,
        "n_ok": len(per_device),
        "n_total": len(devices),
        "rollback": {"status": "not_needed"},
        "terminal": {
            "schema": "faiss.budget-effect-terminal.v1",
            "command_id": params["command_id"],
            "requested_budget_bytes": target,
            "devices": devices,
            "capacity_state": "CAPACITY_CONVERGED",
            "state": state,
            "effect_generation": 7 if state == "EFFECT_READY" else None,
            "pending_work": 0 if state == "EFFECT_READY" else None,
            "reason": "test",
        },
    }


def _install_socket_response(monkeypatch, connector, transform=lambda response: response):
    monkeypatch.setattr(connector, "_compact_before_shrink", lambda _target: None)

    def send(_cmd, **params):
        return transform(_response(params))

    monkeypatch.setattr(connector, "_send_socket_command", send)


def test_connector_accepts_only_bound_effect_ready_exact_receipt(monkeypatch):
    connector = _connector()
    _install_socket_response(monkeypatch, connector)

    results = connector._set_budget_via_socket(1024, timeout_ms=10)

    assert set(results) == {0, 1}
    assert all(result.status == ResizeStatus.SUCCESS for result in results.values())
    assert all(result.actual_budget == 1024 for result in results.values())
    receipt = connector.get_last_budget_effect_receipt()
    assert receipt["terminal_class"] == "EFFECT_READY"
    assert receipt["component_instance_id"] == "vector-index"
    assert receipt["requested_total_bytes"] == 1024
    assert len(receipt["opaque_effect_receipt_digest"]) == 64


@pytest.mark.parametrize(
    "transform,match",
    [
        (
            lambda response: {
                **response,
                "terminal": {**response["terminal"], "state": "CAPACITY_CONVERGED"},
            },
            "effect is not ready",
        ),
        (
            lambda response: {
                **response,
                "terminal": {**response["terminal"], "command_id": "stale-command"},
            },
            "command_id",
        ),
        (
            lambda response: {**response, "per_device": {}},
            "per_device capacity results are empty",
        ),
        (
            lambda response: {
                **response,
                "per_device": {
                    **response["per_device"],
                    "1": {
                        **response["per_device"]["1"],
                        "status": "PARTIAL",
                    },
                },
            },
            "not exact SUCCESS",
        ),
    ],
)
def test_connector_rejects_unproven_or_non_exact_receipt(
    monkeypatch, transform, match
):
    connector = _connector()
    _install_socket_response(monkeypatch, connector, transform)

    results = connector._set_budget_via_socket(1024, timeout_ms=10)

    assert set(results) == {0, 1}
    assert all(result.status == ResizeStatus.FAILED for result in results.values())
    assert all(match in result.error for result in results.values())
    assert connector.get_last_budget_effect_receipt() is None


def test_empty_result_and_partial_actual_fail_bool_collapse(monkeypatch):
    connector = _connector()
    monkeypatch.setattr(
        connector, "set_memory_budget_per_device", lambda *_args, **_kwargs: {}
    )
    assert connector.set_memory_budget(1024) is False

    partial = SimpleNamespace(
        status=ResizeStatus.PARTIAL,
        actual_budget=1024,
    )
    monkeypatch.setattr(
        connector,
        "set_memory_budget_per_device",
        lambda *_args, **_kwargs: {0: partial, 1: partial},
    )
    assert connector.set_memory_budget(1024) is False


def test_budget_snapshot_never_uses_desired_as_actual(monkeypatch):
    connector = _connector()
    connector._component_name = "vector-index"
    connector._component_type = None
    monkeypatch.setattr(connector, "_read_total_size_from_shm", lambda _device: 4096)
    monkeypatch.setattr(connector, "_read_ctrl_snapshot", lambda _device: None)

    snapshot = connector.get_budget_snapshot()

    assert snapshot.per_device_desired == {0: 4096, 1: 4096}
    assert snapshot.per_device_actual == {0: 0, 1: 0}
    assert snapshot.actual_budget_bytes == 0
    assert snapshot.per_device_status == {0: "UNKNOWN", 1: "UNKNOWN"}


def test_native_reply_loss_is_recovered_by_query_not_second_set(monkeypatch):
    connector = _connector()
    calls = []
    response = None

    def send(cmd, **params):
        nonlocal response
        calls.append(cmd)
        if cmd == "set_budget":
            response = _response(params)
            raise TimeoutError("response dropped after apply")
        assert cmd == "get_budget_operation"
        assert params["command_id"] == response["terminal"]["command_id"]
        return {"status": "success", "operation_state": "FINISHED", "response": response}

    monkeypatch.setattr(connector, "_send_socket_command", send)
    result = connector._set_budget_via_socket(1024, timeout_ms=10)
    assert calls == ["set_budget", "get_budget_operation"]
    assert all(row.status == ResizeStatus.SUCCESS for row in result.values())
    assert connector.get_last_budget_effect_receipt()["terminal_class"] == "EFFECT_READY"
    assert connector.budget_state_uncertain is False


def test_legacy_coordinated_eviction_has_long_operation_timeout(monkeypatch):
    connector = _connector()
    seen = {}
    def send(cmd, **params):
        seen.update(cmd=cmd, **params)
        return {"status": "success", "result": {"failed": []}}
    monkeypatch.setattr(connector, "_send_socket_command", send)
    connector.coordinated_shrink_evict_lists({0: [1, 2]})
    assert seen["_rpc_timeout_ms"] >= 60000


def test_late_receipt_survives_health_reconciliation(monkeypatch):
    connector = _connector()
    connector._budget_state_uncertain = True
    connector._pending_budget_operation = {'command_id': 'late', 'target': 1024}
    native = _response({'new_total_bytes': 1024, 'command_id': 'late'})
    calls = []
    def send(cmd, **params):
        calls.append(cmd)
        return {'status': 'success', 'operation_state': 'FINISHED', 'response': native}
    monkeypatch.setattr(connector, '_send_socket_command', send)
    assert connector.reconcile() is True
    recovered = connector.recover_pending_budget_effect()
    assert recovered['operation_state'] == 'CONVERGED'
    assert recovered['effect_receipt']['requested_total_bytes'] == 1024
    assert calls == ['get_budget_operation']
