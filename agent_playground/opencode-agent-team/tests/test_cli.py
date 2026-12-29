import json
import threading
import time
from pathlib import Path

import pytest

from opencode_agent_team import cli


def test_task_rps_defaults_to_immediate_submission():
    assert cli._parser().parse_args([]).task_rps is None


def test_load_instance_ids_from_file(tmp_path):
    instance_file = tmp_path / "instances.txt"
    instance_file.write_text(
        "# selected SWE tasks\n"
        "org__repo-1\n"
        "\n"
        "org__repo-2\n"
        "org__repo-1\n"
    )

    assert cli._load_instance_ids(["org__repo-0"], [instance_file]) == {
        "org__repo-0",
        "org__repo-1",
        "org__repo-2",
    }


def test_cli_runs_tasks_concurrently_and_preserves_prediction_order(tmp_path, monkeypatch):
    instances = [
        {"instance_id": f"org__repo-{index}", "problem_statement": "fix"}
        for index in range(3)
    ]
    state = {"active": 0, "maximum": 0}
    lock = threading.Lock()

    def fake_run(instance, _team, _settings):
        with lock:
            state["active"] += 1
            state["maximum"] = max(state["maximum"], state["active"])
        time.sleep(0.03)
        with lock:
            state["active"] -= 1
        return {
            "instance_id": instance["instance_id"],
            "model_name_or_path": "team",
            "model_patch": instance["instance_id"],
            "error": None,
            "stats": {},
        }

    monkeypatch.setenv("API_KEY", "test")
    monkeypatch.setattr(cli, "locate_opencode", lambda _value: Path("/tmp/opencode"))
    monkeypatch.setattr(cli, "load_instances", lambda *_args: instances)
    monkeypatch.setattr(cli, "run_instance", fake_run)

    assert cli.main(["--workers", "2", "--output-dir", str(tmp_path)]) == 0

    predictions = json.loads((tmp_path / "preds.json").read_text())
    assert state["maximum"] == 2
    assert list(predictions) == [instance["instance_id"] for instance in instances]
    assert json.loads((tmp_path / "summary.json").read_text())["task_count"] == 3


def test_cli_paces_task_submissions_at_task_rps(tmp_path, monkeypatch):
    instances = [
        {"instance_id": f"org__repo-{index}", "problem_statement": "fix"}
        for index in range(3)
    ]
    submitted_at = []
    clock = {"now": 10.0}

    class FakeEvent:
        def is_set(self):
            return False

        def set(self):
            pass

        def wait(self, timeout):
            clock["now"] += timeout
            return False

    class ImmediateExecutor:
        def __init__(self, max_workers):
            assert max_workers == 3

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

        def submit(self, function, *args):
            submitted_at.append(clock["now"])
            future = cli.concurrent.futures.Future()
            future.set_result(function(*args))
            return future

    def fake_run(instance, _team, _settings):
        return {
            "instance_id": instance["instance_id"],
            "model_name_or_path": "team",
            "model_patch": "",
            "error": None,
            "stats": {},
        }

    monkeypatch.setenv("API_KEY", "test")
    monkeypatch.setattr(cli.threading, "Event", FakeEvent)
    monkeypatch.setattr(cli.time, "perf_counter", lambda: clock["now"])
    monkeypatch.setattr(cli.concurrent.futures, "ThreadPoolExecutor", ImmediateExecutor)
    monkeypatch.setattr(cli, "locate_opencode", lambda _value: Path("/tmp/opencode"))
    monkeypatch.setattr(cli, "load_instances", lambda *_args: instances)
    monkeypatch.setattr(cli, "run_instance", fake_run)

    assert cli.main(
        ["--workers", "3", "--task-rps", "2", "--output-dir", str(tmp_path)]
    ) == 0
    assert submitted_at == [10.0, 10.5, 11.0]


@pytest.mark.parametrize("value", ["0", "-1", "nan", "inf"])
def test_cli_rejects_invalid_task_rps(value):
    with pytest.raises(
        SystemExit, match="--task-rps must be a finite number greater than 0"
    ):
        cli.main(["--task-rps", value])


def test_cli_does_not_require_api_key_for_local_endpoint_config(tmp_path, monkeypatch):
    endpoint_config = tmp_path / "endpoints.json"
    endpoint_config.write_text(
        json.dumps(
            {
                "endpoints": {
                    "local": {
                        "base_url": "http://127.0.0.1:8000/v1",
                        "backend": "sglang",
                    }
                },
                "roles": {
                    "swe-lead": "local",
                    "investigator": "local",
                    "patch-planner": "local",
                    "reviewer": "local",
                },
            }
        )
    )
    observed = {}

    def fake_run(instance, _team, settings):
        observed["api_key"] = settings.api_key
        return {
            "instance_id": instance["instance_id"],
            "model_name_or_path": "team",
            "model_patch": "",
            "error": None,
            "stats": {},
        }

    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(cli, "locate_opencode", lambda _value: Path("/tmp/opencode"))
    monkeypatch.setattr(cli, "load_instances", lambda *_args: [{"instance_id": "org__repo-1", "problem_statement": "fix"}])
    monkeypatch.setattr(cli, "run_instance", fake_run)

    assert cli.main(["--output-dir", str(tmp_path), "--endpoint-config", str(endpoint_config)]) == 0
    assert observed["api_key"] == "local-dummy-key"


def test_cli_still_requires_api_key_for_cloud_default_route(tmp_path, monkeypatch):
    monkeypatch.delenv("API_KEY", raising=False)
    monkeypatch.setattr(cli, "locate_opencode", lambda _value: Path("/tmp/opencode"))

    try:
        cli.main(["--output-dir", str(tmp_path)])
    except SystemExit as exc:
        assert "missing API key" in str(exc)
    else:
        raise AssertionError("expected missing API key SystemExit")
