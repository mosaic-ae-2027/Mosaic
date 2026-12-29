import importlib.util
from pathlib import Path
from types import SimpleNamespace


_SOURCE = Path(__file__).parents[1] / "faiss/python/engine/faiss_socket_server.py"
_SPEC = importlib.util.spec_from_file_location(
    "faiss.engine.faiss_socket_server_budget_terminal_under_test", _SOURCE
)
assert _SPEC is not None and _SPEC.loader is not None
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
FaissSocketServer = _MODULE.FaissSocketServer


def _server(devices):
    return FaissSocketServer(
        SimpleNamespace(_gpu_device_ids=list(devices)),
        component_name="budget-terminal-test",
    )


def _exact(target, devices=(0, 1)):
    return {
        str(device): {
            "status": "SUCCESS",
            "actual_budget": target,
            "available_bytes": 0,
            "error": "",
        }
        for device in devices
    }


def _install_native_effect(monkeypatch, server, *, ready=True, reason="pending"):
    context = {
        "generation": 11,
        "target_bytes": 0,
        "devices": [0, 1],
        "shards": [object(), object()],
        "observed": {
            0: {"actual_budget": 100, "available_bytes": 10},
            1: {"actual_budget": 100, "available_bytes": 10},
        },
        "armed_shards": [0, 1],
    }

    def begin(*, requested_budget, **_kwargs):
        context["target_bytes"] = requested_budget
        return context, ""

    monkeypatch.setattr(server, "_begin_native_budget_effect", begin)
    monkeypatch.setattr(
        server,
        "_prepare_native_budget_shrink_locked",
        lambda **_kwargs: {"ready": True, "rebalance": []},
    )
    monkeypatch.setattr(
        server,
        "_finish_native_budget_effect_locked",
        lambda **_kwargs: (
            {"ready": True, "generation": 11, "pending_work": 0}
            if ready
            else {"ready": False, "reason": reason}
        ),
    )
    monkeypatch.setattr(server, "_cancel_native_budget_effect", lambda _ctx: None)


def test_empty_device_inventory_fails_closed_without_budget_write(monkeypatch):
    server = _server([])
    monkeypatch.setattr(
        server,
        "_write_budget_to_devices",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("empty inventory must not write")
        ),
    )

    response = server._cmd_set_budget(
        {"new_total_bytes": 1024, "command_id": "cmd-empty"}
    )

    assert response["per_device"] == {}
    assert response["terminal"]["state"] == "FAILED"
    assert response["terminal"]["capacity_state"] == "CAPACITY_FAILED"
    assert response["terminal"]["command_id"] == "cmd-empty"


def test_exact_expand_with_native_proof_is_effect_ready(monkeypatch):
    target = 200
    server = _server([0, 1])
    monkeypatch.setattr(
        server, "_read_budget_from_devices", lambda _devices: {0: 100, 1: 100}
    )
    monkeypatch.setattr(server, "_write_budget_to_devices", lambda *_args: {})
    monkeypatch.setattr(
        server,
        "_poll_devices_budget",
        lambda *_args, **_kwargs: _exact(target),
    )
    _install_native_effect(monkeypatch, server)

    response = server._cmd_set_budget(
        {"new_total_bytes": target, "command_id": "cmd-expand"}
    )

    terminal = response["terminal"]
    assert response["n_ok"] == 2
    assert terminal["capacity_state"] == "CAPACITY_CONVERGED"
    assert terminal["state"] == "EFFECT_READY"
    assert terminal["effect_generation"] == 11
    assert terminal["pending_work"] == 0


def test_exact_capacity_stays_unready_when_native_pending_is_unproven(monkeypatch):
    target = 100
    server = _server([0, 1])
    monkeypatch.setattr(
        server, "_read_budget_from_devices", lambda _devices: {0: 200, 1: 200}
    )
    monkeypatch.setattr(server, "_write_budget_to_devices", lambda *_args: {})
    monkeypatch.setattr(
        server,
        "_poll_devices_budget",
        lambda *_args, **_kwargs: _exact(target),
    )
    _install_native_effect(
        monkeypatch, server, ready=False, reason="worker pending on shard 1"
    )

    terminal = server._cmd_set_budget(
        {"new_total_bytes": target, "command_id": "cmd-shrink-1"}
    )["terminal"]

    assert terminal["capacity_state"] == "CAPACITY_CONVERGED"
    assert terminal["state"] == "CAPACITY_CONVERGED"
    assert terminal["effect_generation"] is None
    assert terminal["pending_work"] is None
    assert terminal["command_id"] == "cmd-shrink-1"
    assert terminal["reason"] == "worker pending on shard 1"


def test_native_finish_requires_all_shards_and_runs_lfu_rebalance(monkeypatch):
    import faiss.gpu_wrappers as gpu_wrappers

    devices = [0, 1, 2, 3]
    server = _server(devices)
    shards = [object() for _ in devices]
    context = {
        "generation": 23,
        "target_bytes": 100,
        "devices": devices,
        "shards": shards,
        "observed": {
            0: {"actual_budget": 200, "available_bytes": 7},
            1: {"actual_budget": 200, "available_bytes": 9},
            2: {"actual_budget": 200, "available_bytes": 11},
            3: {"actual_budget": 200, "available_bytes": 13},
        },
        "armed_shards": [0, 1, 2, 3],
    }
    idle = [
        {
            "generation": 23,
            "target_bytes": 100,
            "pending_shrink_bytes": 0,
            "pending_fetch_bytes": 0,
            "worker_in_flight": 0,
            "completed_generation": 0,
            "armed": True,
        }
        for _ in shards
    ]
    completed = [
        {**state, "completed_generation": 23} for state in idle
    ]
    monkeypatch.setattr(
        server,
        "_await_native_budget_effect_idle",
        lambda *_args, **_kwargs: (idle, ""),
    )
    monkeypatch.setattr(
        server,
        "_read_native_budget_effect_states",
        lambda _context: (completed, ""),
    )
    monkeypatch.setattr(
        gpu_wrappers,
        "GpuIndexIVFFlat_rebalanceWithExtentOptions",
        object(),
        raising=False,
    )
    calls = []

    def rebalance(shard, **kwargs):
        calls.append((shard, kwargs))
        return {"lists_fetched": 1, "lists_evicted": 0}

    monkeypatch.setattr(gpu_wrappers, "rebalance_ivf_lists", rebalance)
    monkeypatch.setattr(
        gpu_wrappers, "complete_budget_effect", lambda _shard, _generation: True,
        raising=False,
    )

    proof = server._finish_native_budget_effect_locked(
        context=context, timeout_ms=10
    )

    assert proof["ready"] is True
    assert proof["generation"] == 23
    assert proof["pending_work"] == 0
    assert len(calls) == 4
    assert sorted(call[1]["reserve_bytes"] for call in calls) == [4, 5, 6, 7]
    assert all(call[1]["sort_by_frequency"] is True for call in calls)
    assert all(call[1]["target_gpu_fill_fraction"] == 1.0 for call in calls)
    assert all(call[1]["allocation_domain"] == "backing" for call in calls)


def test_native_prepare_places_target_in_backing_before_physical_shrink(
    monkeypatch,
):
    import faiss.gpu_wrappers as gpu_wrappers

    server = _server([0, 1])
    shards = [object(), object()]
    context = {
        "generation": 41,
        "target_bytes": 100,
        "devices": [0, 1],
        "shards": shards,
        "observed": {
            0: {"actual_budget": 200, "available_bytes": 20},
            1: {"actual_budget": 200, "available_bytes": 40},
        },
        "armed_shards": [0, 1],
    }
    monkeypatch.setattr(
        server,
        "_await_native_budget_effect_idle",
        lambda *_args, **_kwargs: ([{"pending_fetch_bytes": 0}] * 2, ""),
    )
    monkeypatch.setattr(
        gpu_wrappers,
        "GpuIndexIVFFlat_rebalanceWithExtentOptions",
        object(),
        raising=False,
    )
    calls = []

    def rebalance(shards_arg, options, *, include_timing):
        calls.append((shards_arg, options, include_timing))
        return [
            {"budget_estimated": False, "lists_fetched": 1},
            {"budget_estimated": False, "lists_fetched": 2},
        ]

    monkeypatch.setattr(gpu_wrappers, "rebalance_ivf_shards", rebalance)

    proof = server._prepare_native_budget_shrink_locked(
        context=context, timeout_ms=1000
    )

    assert proof["ready"] is True
    assert len(calls) == 1
    assert calls[0][0] == shards
    assert calls[0][2] is True
    options = calls[0][1]
    assert [row["reserve_bytes"] for row in options] == [10, 20]
    assert all(row["allocation_domain"] == "backing" for row in options)
    assert all(row["promote_target_to_backing"] is True for row in options)
    assert all(row["prepare_backing_extent_bytes"] == 100 for row in options)


def test_budget_shrink_prepares_backing_before_capacity_write(monkeypatch):
    server = _server([0, 1])
    target = 100
    order = []
    monkeypatch.setattr(
        server, "_read_budget_from_devices", lambda _devices: {0: 200, 1: 200}
    )
    _install_native_effect(monkeypatch, server)

    def prepare(**_kwargs):
        order.append("prepare")
        return {"ready": True, "rebalance": [{"lists_fetched": 1}]}

    def write(*_args):
        order.append("write")
        return {}

    def finish(**_kwargs):
        order.append("finish")
        return {"ready": True, "generation": 11, "pending_work": 0}

    monkeypatch.setattr(server, "_prepare_native_budget_shrink_locked", prepare)
    monkeypatch.setattr(server, "_write_budget_to_devices", write)
    monkeypatch.setattr(
        server, "_poll_devices_budget", lambda *_args, **_kwargs: _exact(target)
    )
    monkeypatch.setattr(server, "_finish_native_budget_effect_locked", finish)

    response = server._cmd_set_budget(
        {"new_total_bytes": target, "command_id": "cmd-shrink-order"}
    )

    assert response["terminal"]["state"] == "EFFECT_READY"
    assert order == ["prepare", "write", "finish"]


def test_native_begin_arms_exact_homogeneous_four_shard_inventory(monkeypatch):
    import faiss.gpu_pool_controller as pool_controller
    import faiss.gpu_wrappers as gpu_wrappers

    devices = [0, 1, 2, 3]
    server = _server(devices)
    shards = [object() for _ in devices]
    monkeypatch.setattr(server, "_get_shards", lambda: shards)

    class Controller:
        def __init__(self, device):
            self.device = device

        def query(self):
            return {"actual_size": 200 + self.device,
                    "available": 20 + self.device}

    monkeypatch.setattr(
        pool_controller,
        "get_pool_controller",
        lambda device: Controller(device),
    )
    calls = []
    monkeypatch.setattr(
        gpu_wrappers,
        "begin_budget_effect",
        lambda shard, generation, target: (
            calls.append((shard, generation, target)) or True
        ),
        raising=False,
    )

    context, error = server._begin_native_budget_effect(
        devices=devices,
        requested_budget=100,
        generation=31,
    )

    assert error == ""
    assert context["armed_shards"] == [0, 1, 2, 3]
    assert len(calls) == 4
    assert all(generation == 31 and target == 100 for _, generation, target in calls)
    assert context["observed"][3] == {
        "actual_budget": 203,
        "available_bytes": 23,
    }


def test_native_finish_fails_closed_before_rebalance_when_worker_is_pending(
    monkeypatch,
):
    server = _server([0, 1])
    context = {
        "generation": 29,
        "target_bytes": 100,
        "devices": [0, 1],
        "shards": [object(), object()],
        "observed": {},
        "armed_shards": [0, 1],
    }
    monkeypatch.setattr(
        server,
        "_await_native_budget_effect_idle",
        lambda *_args, **_kwargs: (
            [{"pending_fetch_bytes": 64}],
            "native resize-worker effect timeout",
        ),
    )
    cancelled = []
    monkeypatch.setattr(
        server, "_cancel_native_budget_effect", lambda ctx: cancelled.append(ctx)
    )

    proof = server._finish_native_budget_effect_locked(
        context=context, timeout_ms=1
    )

    assert proof["ready"] is False
    assert "timeout" in proof["reason"]
    assert cancelled == [context]


def test_native_finish_rejects_incomplete_armed_inventory_before_rebalance(
    monkeypatch,
):
    import faiss.gpu_wrappers as gpu_wrappers

    server = _server([0, 1, 2, 3])
    context = {
        "generation": 37,
        "target_bytes": 100,
        "devices": [0, 1, 2, 3],
        "shards": [object(), object(), object(), object()],
        "observed": {},
        "armed_shards": [0, 1, 2],
    }
    monkeypatch.setattr(
        gpu_wrappers,
        "rebalance_ivf_lists",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(
            AssertionError("incomplete inventory must not rebalance")
        ),
    )
    cancelled = []
    monkeypatch.setattr(
        server, "_cancel_native_budget_effect", lambda ctx: cancelled.append(ctx)
    )

    proof = server._finish_native_budget_effect_locked(
        context=context, timeout_ms=10
    )

    assert proof["ready"] is False
    assert "exact armed shard/device inventory" in proof["reason"]
    assert cancelled == [context]


def test_partial_or_non_exact_device_never_produces_effect_ready():
    server = _server([0, 1])
    per_device = _exact(100)
    per_device["1"] = {
        "status": "PARTIAL",
        "actual_budget": 101,
        "available_bytes": 0,
        "error": "partial",
    }

    terminal = server._budget_effect_terminal(
        command_id="cmd-partial",
        requested_budget=100,
        devices=[0, 1],
        previous_budgets={0: 200, 1: 200},
        per_device=per_device,
        is_shrink_request=True,
    )

    assert terminal["state"] == "FAILED"
    assert terminal["capacity_state"] == "CAPACITY_FAILED"
    assert terminal["effect_generation"] is None


def test_missing_pool_controller_is_failed_not_desired_as_actual(monkeypatch):
    import faiss.gpu_pool_controller as pool_controller

    server = _server([0])
    monkeypatch.setattr(pool_controller, "get_pool_controller", lambda _device: None)

    result = server._poll_budget_convergence(0, 4096, timeout_ms=1)

    assert result["status"] == "FAILED"
    assert result["actual_budget"] == 0
    assert "unobservable" in result["error"]


def test_budget_command_replay_and_query_do_not_repeat_native_work(monkeypatch):
    server = _server([0, 1])
    calls = []
    response = {"status": "success", "per_device": _exact(100)}
    monkeypatch.setattr(server, "_execute_budget_operation", lambda message: calls.append(message) or response)
    command = {"new_total_bytes": 100, "command_id": "lost-reply"}
    assert server._cmd_set_budget(command) == response
    operation = server._cmd_get_budget_operation("lost-reply")
    assert operation["operation_state"] == "FINISHED"
    assert operation["response"] == response
    assert server._cmd_set_budget(command) == response
    assert len(calls) == 1
    conflict = server._cmd_set_budget({**command, "new_total_bytes": 200})
    assert conflict["status"] == "error"
    assert len(calls) == 1
    assert _server([0, 1])._cmd_get_budget_operation("lost-reply")["operation_state"] == "UNKNOWN"


def test_native_rebalance_can_expand_from_zero_without_division_by_zero():
    options = FaissSocketServer._native_rebalance_options_for_shard({
        "devices": [0], "observed": {0: {"actual_budget": 0, "available_bytes": 0}},
        "target_bytes": 128 * 1024**2,
    }, 0, prepare_shrink=False)
    assert options["reserve_bytes"] == 0
    assert options["allocation_domain"] == "fresh"


def test_full_residency_endpoint_does_not_scale_transient_free_holes():
    options = FaissSocketServer._native_rebalance_options_for_shard({
        "devices": [0], "observed": {0: {"actual_budget": 128, "available_bytes": 40}},
        "target_bytes": 1024, "full_residency_budget_bytes": {0: 1000},
    }, 0, prepare_shrink=False)
    assert options["reserve_bytes"] == 0
    assert options["allocation_domain"] == "fresh"


def test_native_begin_does_not_mistake_missing_chunk_inventory_for_zero(monkeypatch):
    import faiss.gpu_pool_controller as pool_controller
    import faiss.gpu_wrappers as gpu_wrappers

    server = _server([0])
    server._engine._gpu_resources = [object()]
    monkeypatch.setattr(server, "_get_shards", lambda: [object()])
    monkeypatch.setattr(gpu_wrappers, "get_chunk_info", lambda *_args: [])
    monkeypatch.setattr(pool_controller, "get_pool_controller", lambda _device:
                        SimpleNamespace(read_ctrl_block=lambda: SimpleNamespace(actual_size_bytes=200)))
    monkeypatch.setattr(gpu_wrappers, "begin_budget_effect", lambda *_args:
                        (_ for _ in ()).throw(AssertionError("must not arm unproven capacity")), raising=False)
    context, error = server._begin_native_budget_effect(devices=[0], requested_budget=100, generation=1)
    assert "chunk inventory disagrees" in error
    assert context["armed_shards"] == []


def test_native_begin_accepts_proven_zero_chunk_inventory(monkeypatch):
    import faiss.gpu_pool_controller as pool_controller
    import faiss.gpu_wrappers as gpu_wrappers

    server = _server([0])
    server._engine._gpu_resources = [object()]
    monkeypatch.setattr(server, "_get_shards", lambda: [object()])
    monkeypatch.setattr(gpu_wrappers, "get_chunk_info", lambda *_args: [])
    monkeypatch.setattr(pool_controller, "get_pool_controller", lambda _device:
                        SimpleNamespace(read_ctrl_block=lambda: SimpleNamespace(actual_size_bytes=0)))
    monkeypatch.setattr(gpu_wrappers, "begin_budget_effect", lambda *_args: True, raising=False)
    context, error = server._begin_native_budget_effect(devices=[0], requested_budget=100, generation=1)
    assert error == ""
    assert context["observed"][0] == {"actual_budget": 0, "available_bytes": 0}
    assert context["armed_shards"] == [0]
