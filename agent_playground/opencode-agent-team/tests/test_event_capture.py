from __future__ import annotations

import concurrent.futures
import json
import threading
import time
from pathlib import Path

import pytest

from opencode_agent_team import event_capture as capture_module
from opencode_agent_team.event_capture import FileEventStateCapture
from opencode_agent_team.event_ordinal import FileEventOrdinalCoordinator
from opencode_agent_team.event_treatment import commit_event_treatment_terminal


def _write_config(tmp_path: Path) -> Path:
    path = tmp_path / "config.json"
    path.write_text(
        json.dumps(
            {
                "schema_version": "ame.opencode-event-state-capture.v1",
                "output_dir": str(tmp_path / "events"),
                "timeout_s": 1,
                "poll_interval_s": 0.001,
                "components": {
                    "parent": {
                        "ipc_name": "parent-ipc",
                        "component_instance_id": "llm:parent:kv",
                    },
                    "child": {
                        "ipc_name": "child-ipc",
                        "component_instance_id": "llm:child:kv",
                    },
                },
                "targets": {"root-a": {"sequence": 3, "agent": "reviewer"}},
            }
        ),
        encoding="utf-8",
    )
    return path


def test_capture_is_inert_without_explicit_environment(monkeypatch):
    monkeypatch.delenv("OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", raising=False)
    assert FileEventStateCapture.from_environment("root-a", None) is None


def test_protocol_import_failure_persists_selected_event_failure(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )

    def fail_protocol_import():
        raise capture_module.EventStateCaptureError("protocol unavailable")

    monkeypatch.setattr(capture_module, "_protocol_client", fail_protocol_import)
    capture = FileEventStateCapture.from_environment("root-a", None)
    assert capture is not None

    with pytest.raises(capture_module.EventStateCaptureError, match="unavailable"):
        capture.capture_if_target(
            completed_request_count=3,
            agent="reviewer",
            application_id="child-a",
            parent_application_id="parent-a",
            target_component_id="llm:child:kv",
            resource_scope_bindings={},
        )

    failures = list((tmp_path / "events").glob("*.failed.json"))
    assert len(failures) == 1
    assert "protocol unavailable" in json.loads(failures[0].read_text())["error"]


def test_natural_event_commits_all_components_before_wait_and_has_no_release(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )
    operations = []

    def commit(ipc_name, *, capture_id, component_instance_id):
        operations.append(("commit", ipc_name))
        return {
            "request_digest": f"request-{component_instance_id}",
            "capture_id": capture_id,
        }

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        operations.append(("wait", ipc_name))
        base = 1_000_000 if ipc_name == "child-ipc" else 1_020_000
        return {
            "status": "OBSERVED",
            "capture_id": capture_id,
            "component_instance_id": component_instance_id,
            "terminal_digest": f"terminal-{component_instance_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(
        capture_module, "_protocol_client", lambda: (commit, wait)
    )
    capture = FileEventStateCapture.from_environment("root-a", None)
    assert capture is not None
    assert capture.capture_if_target(
        completed_request_count=2,
        agent="reviewer",
        application_id="child-a",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings={},
    ) is None

    reference = capture.capture_if_target(
        completed_request_count=3,
        agent="reviewer",
        application_id="child-a",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings={
            "llm:child:kv": [
                {
                    "application_continuation_id": "child-a",
                    "backend_session_id": "backend-child-a",
                }
            ]
        },
        request_shape={"requested_generation_bound_tokens": 16384},
    )

    assert reference is not None
    assert [item[0] for item in operations] == [
        "commit",
        "commit",
        "wait",
        "wait",
    ]
    assert reference["global_barrier"] is False
    assert reference["release_signal"] is None
    assert reference["actuation"] is None
    assert reference["cross_component_snapshot_skew_ns"] == 20_000
    materialized = json.loads(Path(reference["materialized_path"]).read_text())
    observed = json.loads(Path(reference["observed_path"]).read_text())
    assert materialized["resource_scope_bindings"]["llm:child:kv"][0][
        "backend_session_id"
    ] == "backend-child-a"
    assert observed["side_effects"] is False
    assert not list((tmp_path / "events").glob("*release*"))
    assert capture.capture_if_target(
        completed_request_count=3,
        agent="reviewer",
        application_id="duplicate",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings={},
    ) is None


def test_candidate_targets_are_bound_to_commit_and_wait(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["components"]["parent"]["candidate_target_budget_bytes"] = [
        300,
        100,
        300,
    ]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )
    calls = []

    def commit(ipc_name, *, capture_id, component_instance_id, **kwargs):
        calls.append(("commit", ipc_name, kwargs))
        return {"request_digest": f"request-{component_instance_id}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
        **kwargs,
    ):
        calls.append(("wait", ipc_name, kwargs))
        base = 1_000_000 if ipc_name == "child-ipc" else 2_000_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{component_instance_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
            },
        }

    monkeypatch.setattr(capture_module, "_protocol_client", lambda: (commit, wait))
    capture = FileEventStateCapture.from_environment("root-a", None)
    assert capture is not None
    reference = capture.capture_if_target(
        completed_request_count=3,
        agent="reviewer",
        application_id="child-a",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings={},
    )

    assert reference is not None
    parent_calls = [item for item in calls if item[1] == "parent-ipc"]
    assert [item[2]["candidate_target_budget_bytes"] for item in parent_calls] == [
        (100, 300),
        (100, 300),
    ]
    child_calls = [item for item in calls if item[1] == "child-ipc"]
    assert all("candidate_target_budget_bytes" not in item[2] for item in child_calls)


def test_nonpositive_candidate_target_is_rejected_at_configuration_boundary(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["components"]["parent"]["candidate_target_budget_bytes"] = [0]
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )

    with pytest.raises(Exception, match="candidate target budgets must be positive"):
        FileEventStateCapture.from_environment("root-a", None)


def test_capture_revalidates_only_stale_component_until_versions_converge(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["maximum_cross_component_skew_ms"] = 50
    config["max_revalidation_rounds"] = 2
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )
    operations = []
    child_waits = 0

    def commit(ipc_name, *, capture_id, component_instance_id):
        operations.append(("commit", ipc_name, capture_id))
        return {"request_digest": f"request-{capture_id}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        nonlocal child_waits
        operations.append(("wait", ipc_name, capture_id))
        if ipc_name == "child-ipc":
            child_waits += 1
            base = 1_000_000 if child_waits == 1 else 211_000_000
        else:
            base = 201_000_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{capture_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(
        capture_module, "_protocol_client", lambda: (commit, wait)
    )
    capture = FileEventStateCapture.from_environment("root-a", None)
    assert capture is not None
    reference = capture.capture_if_target(
        completed_request_count=3,
        agent="reviewer",
        application_id="child-a",
        parent_application_id="parent-a",
        target_component_id="llm:child:kv",
        resource_scope_bindings={},
    )

    assert reference is not None
    assert [(kind, ipc) for kind, ipc, _ in operations] == [
        ("commit", "child-ipc"),
        ("commit", "parent-ipc"),
        ("wait", "child-ipc"),
        ("wait", "parent-ipc"),
        ("commit", "child-ipc"),
        ("wait", "child-ipc"),
    ]
    assert reference["revalidation_round_count"] == 1
    assert reference["skew_converged"] is True
    assert reference["cross_component_snapshot_skew_ns"] == 10_000_000
    observed = json.loads(Path(reference["observed_path"]).read_text())
    assert observed["observation_rounds"][1]["revalidated_components"] == [
        "child"
    ]


def test_v2_only_fourth_global_event_captures_state_and_other_roots_do_not_wait(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["schema_version"] = "ame.opencode-event-state-capture.v2"
    config["targets"] = {
        f"root-{index}": {"sequence": 3, "agent": "reviewer"}
        for index in range(1, 5)
    }
    config["global_ordinal"] = {
        "run_id": "f1-cpu-test",
        "directory": str(tmp_path / "ordinal"),
        "trigger_ordinal": 4,
        "expected_event_count": 8,
    }
    config["capture_only_trigger"] = True
    config["treatment_terminal"] = {
        "run_id": "f1-cpu-test",
        "directory": str(tmp_path / "treatment"),
        "timeout_s": 2,
        "poll_interval_s": 0.001,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )
    operations = []

    def commit(ipc_name, *, capture_id, component_instance_id):
        operations.append(("commit", ipc_name))
        return {"request_digest": f"request-{capture_id}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        operations.append(("wait", ipc_name))
        base = 1_000_000 if ipc_name == "child-ipc" else 2_000_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{capture_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(capture_module, "_protocol_client", lambda: (commit, wait))
    controller_error = []

    def confirm_control() -> None:
        deadline = time.monotonic() + 2
        try:
            while time.monotonic() < deadline:
                observed_paths = list((tmp_path / "events").glob("*.observed.json"))
                if observed_paths:
                    observed = json.loads(observed_paths[0].read_text())
                    commit_event_treatment_terminal(
                        tmp_path / "treatment",
                        {
                            "schema_version": (
                                "ame.opencode-event-treatment-terminal.v1"
                            ),
                            "run_id": "f1-cpu-test",
                            "capture_id": observed["capture_id"],
                            "event_state_digest": observed["event_state_digest"],
                            "candidate_id": "P56_C104",
                            "assignment_digest": "frozen-assignment",
                            "terminal_status": "NO_ACTION_CONFIRMED",
                            "action_kind": "NO_ACTION",
                            "no_budget_command": True,
                            "component_terminals": [],
                            "budget_generations_before": {"parent": 1, "child": 1},
                            "budget_generations_after": {"parent": 1, "child": 1},
                        },
                    )
                    return
                time.sleep(0.001)
            raise TimeoutError("controller did not observe trigger state")
        except Exception as exc:  # noqa: BLE001
            controller_error.append(exc)

    controller = threading.Thread(target=confirm_control)
    controller.start()
    references = []
    for index in range(1, 5):
        capture = FileEventStateCapture.from_environment(f"root-{index}", None)
        assert capture is not None
        references.append(
            capture.capture_if_target(
                completed_request_count=3,
                agent="reviewer",
                application_id=f"child-{index}",
                parent_application_id=f"parent-{index}",
                target_component_id="llm:child:kv",
                resource_scope_bindings={},
            )
        )
    controller.join(timeout=3)
    assert not controller.is_alive()
    assert not controller_error

    assert [
        item["global_event_ordinal_claim"]["ordinal"] for item in references
    ] == [1, 2, 3, 4]
    assert [item["state_capture_performed"] for item in references] == [
        False,
        False,
        False,
        True,
    ]
    assert [kind for kind, _ in operations] == [
        "commit",
        "commit",
        "wait",
        "wait",
    ]
    assert all(item["global_barrier"] is False for item in references)
    assert all(item["release_signal"] is None for item in references)
    assert references[3]["treatment_terminal"]["terminal_status"] == (
        "NO_ACTION_CONFIRMED"
    )
    assert references[3]["actuation"]["candidate_id"] == "P56_C104"


def test_v3_captures_only_preregistered_global_ordinals(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["schema_version"] = "ame.opencode-event-state-capture.v3"
    config["targets"] = {
        f"root-{index}": {"sequence": 3, "agent": "reviewer"}
        for index in range(1, 7)
    }
    config["global_ordinal"] = {
        "run_id": "three-cut-cpu-test",
        "directory": str(tmp_path / "ordinal"),
        "trigger_ordinal": 4,
        "capture_ordinals": [2, 4, 6],
        "expected_event_count": 6,
    }
    config["capture_only_selected_ordinals"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )
    operations = []

    def commit(ipc_name, *, capture_id, component_instance_id):
        operations.append(("commit", ipc_name, capture_id))
        return {"request_digest": f"request-{capture_id}-{component_instance_id}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        operations.append(("wait", ipc_name, capture_id))
        base = 1_000_000 if ipc_name == "child-ipc" else 2_000_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{capture_id}-{component_instance_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(capture_module, "_protocol_client", lambda: (commit, wait))
    references = []
    for index in range(1, 7):
        capture = FileEventStateCapture.from_environment(f"root-{index}", None)
        assert capture is not None
        references.append(
            capture.capture_if_target(
                completed_request_count=3,
                agent="reviewer",
                application_id=f"child-{index}",
                parent_application_id=f"parent-{index}",
                target_component_id="llm:child:kv",
                resource_scope_bindings={},
            )
        )

    assert [item["state_capture_performed"] for item in references] == [
        False,
        True,
        False,
        True,
        False,
        True,
    ]
    assert [item["global_event_ordinal_claim"]["ordinal"] for item in references] == [
        1,
        2,
        3,
        4,
        5,
        6,
    ]
    assert len(list((tmp_path / "events").glob("*.observed.json"))) == 3
    assert [kind for kind, _, _ in operations].count("commit") == 6
    assert [kind for kind, _, _ in operations].count("wait") == 6
    materialized = [
        json.loads(path.read_text())
        for path in (tmp_path / "events").glob("*.materialized.json")
    ]
    assert all(
        item["state_capture_selection"]
        == {
            "mode": "SELECTED_GLOBAL_ORDINALS",
            "capture_ordinals": [2, 4, 6],
        }
        for item in materialized
    )


def test_v3_multi_cut_rejects_treatment_waiting(tmp_path: Path, monkeypatch):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["schema_version"] = "ame.opencode-event-state-capture.v3"
    config["global_ordinal"] = {
        "run_id": "invalid-multicut-treatment",
        "directory": str(tmp_path / "ordinal"),
        "trigger_ordinal": 2,
        "capture_ordinals": [1, 2, 3],
        "expected_event_count": 3,
    }
    config["capture_only_selected_ordinals"] = True
    config["treatment_terminal"] = {
        "run_id": "invalid-multicut-treatment",
        "directory": str(tmp_path / "treatment"),
        "timeout_s": 1,
    }
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )

    with pytest.raises(
        capture_module.EventStateCaptureError,
        match="cannot target multiple capture ordinals",
    ):
        FileEventStateCapture.from_environment("root-a", None)


def test_v2_w16_nontriggers_forward_while_trigger_state_capture_is_blocked(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["schema_version"] = "ame.opencode-event-state-capture.v2"
    config["targets"] = {
        f"root-{index}": {"sequence": 3, "agent": "reviewer"}
        for index in range(1, 17)
    }
    config["global_ordinal"] = {
        "run_id": "w16-trigger-only-cpu-test",
        "directory": str(tmp_path / "ordinal"),
        "trigger_ordinal": 8,
        "expected_event_count": 16,
    }
    config["capture_only_trigger"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )

    operation_lock = threading.Lock()
    operations = []
    first_wait_entered = threading.Event()
    release_state_capture = threading.Event()

    def commit(ipc_name, *, capture_id, component_instance_id):
        with operation_lock:
            operations.append(("commit", ipc_name, capture_id))
        return {"request_digest": f"request-{component_instance_id}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        first_wait_entered.set()
        if not release_state_capture.wait(timeout=2):
            raise TimeoutError("test did not release trigger state capture")
        with operation_lock:
            operations.append(("wait", ipc_name, capture_id))
        base = 1_000_000 if ipc_name == "child-ipc" else 2_000_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{component_instance_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(capture_module, "_protocol_client", lambda: (commit, wait))
    start_barrier = threading.Barrier(16)

    def capture_root(index: int):
        capture = FileEventStateCapture.from_environment(f"root-{index}", None)
        assert capture is not None
        start_barrier.wait(timeout=2)
        return capture.capture_if_target(
            completed_request_count=3,
            agent="reviewer",
            application_id=f"child-{index}",
            parent_application_id=f"parent-{index}",
            target_component_id="llm:child:kv",
            resource_scope_bindings={},
        )

    with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
        futures = [executor.submit(capture_root, index) for index in range(1, 17)]
        assert first_wait_entered.wait(timeout=2)
        coordinator = FileEventOrdinalCoordinator(
            run_id="w16-trigger-only-cpu-test",
            directory=tmp_path / "ordinal",
            trigger_ordinal=8,
            expected_event_count=16,
        )
        deadline = time.monotonic() + 2
        manifest = coordinator.validate_manifest()
        while len(manifest["entries"]) < 16 and time.monotonic() < deadline:
            time.sleep(0.001)
            manifest = coordinator.validate_manifest()
        assert len(manifest["entries"]) == 16

        while sum(future.done() for future in futures) < 15 and time.monotonic() < deadline:
            time.sleep(0.001)
        assert sum(future.done() for future in futures) == 15
        release_state_capture.set()
        references = [future.result(timeout=2) for future in futures]

    assert sorted(
        item["global_event_ordinal_claim"]["ordinal"] for item in references
    ) == list(range(1, 17))
    trigger = [item for item in references if item["state_capture_performed"]]
    nontriggers = [item for item in references if not item["state_capture_performed"]]
    assert len(trigger) == 1
    assert trigger[0]["global_event_ordinal_claim"]["ordinal"] == 8
    assert len(nontriggers) == 15
    assert all(
        item["schema_version"] == "ame.opencode-event-ordinal-ref.v1"
        and "observed_path" not in item
        for item in nontriggers
    )
    assert [operation[0] for operation in operations].count("commit") == 2
    assert [operation[0] for operation in operations].count("wait") == 2
    assert len(list((tmp_path / "events").glob("*.materialized.json"))) == 16
    assert len(list((tmp_path / "events").glob("*.observed.json"))) == 1


def test_v2_continuation_local_selector_survives_root_global_interleaving(
    tmp_path: Path, monkeypatch
):
    config_path = _write_config(tmp_path)
    config = json.loads(config_path.read_text())
    config["schema_version"] = "ame.opencode-event-state-capture.v2"
    config["targets"] = {
        "root-a": {
            "sequence": 8,
            "agent": "investigator",
            "selector": {
                "kind": "unique_role_continuation_local_request",
                "continuation_request_ordinal": 4,
                "require_parent_application": True,
            },
        }
    }
    config["global_ordinal"] = {
        "run_id": "continuation-local-cpu-test",
        "directory": str(tmp_path / "ordinal"),
        "trigger_ordinal": 1,
        "expected_event_count": 1,
    }
    config["capture_only_trigger"] = True
    config_path.write_text(json.dumps(config), encoding="utf-8")
    monkeypatch.setenv(
        "OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", str(config_path)
    )

    def commit(ipc_name, *, capture_id, component_instance_id):
        return {"request_digest": f"request-{component_instance_id}"}

    def wait(
        ipc_name,
        *,
        capture_id,
        component_instance_id,
        timeout_s,
        poll_interval_s,
    ):
        base = 1_000_000 if ipc_name == "child-ipc" else 2_000_000
        return {
            "status": "OBSERVED",
            "terminal_digest": f"terminal-{component_instance_id}",
            "state_stamp": {
                "capture_started_monotonic_ns": base,
                "capture_finished_monotonic_ns": base + 10_000,
                "actuation": None,
                "side_effects": False,
            },
            "actuation": None,
            "side_effects": False,
        }

    monkeypatch.setattr(capture_module, "_protocol_client", lambda: (commit, wait))
    capture = FileEventStateCapture.from_environment("root-a", None)
    assert capture is not None
    calls = [
        (2, "investigator", "investigator-a", "parent-a"),
        (4, "patch-planner", "planner-a", "parent-a"),
        (5, "investigator", "investigator-a", "parent-a"),
        (8, "investigator", "investigator-a", "parent-a"),
        (11, "patch-planner", "planner-a", "parent-a"),
        (12, "investigator", "investigator-a", "parent-a"),
    ]
    references = [
        capture.capture_if_target(
            completed_request_count=completed,
            agent=agent,
            application_id=application_id,
            parent_application_id=parent_id,
            target_component_id="llm:child:kv",
            resource_scope_bindings={},
        )
        for completed, agent, application_id, parent_id in calls
    ]
    assert references[:-1] == [None] * 5
    assert references[-1] is not None
    materialized = json.loads(Path(references[-1]["materialized_path"]).read_text())
    assert materialized["sequence"] == 8
    assert materialized["observed_completed_request_count"] == 12
    assert materialized["observed_continuation_request_ordinal"] == 4
    assert materialized["target_selector"]["kind"] == (
        "unique_role_continuation_local_request"
    )
