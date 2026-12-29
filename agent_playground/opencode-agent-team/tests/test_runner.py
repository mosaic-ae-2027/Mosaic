import json
import subprocess

import opencode_agent_team.runner as runner
from opencode_agent_team.runner import (
    DockerTask,
    aggregate_results,
    expected_image,
    find_image_archive,
    load_instances,
    write_predictions,
)


def test_docker_task_uses_optional_cpuset(monkeypatch):
    commands = []

    def fake_run(command, **_kwargs):
        commands.append(command)
        return type("Result", (), {"returncode": 0})()

    monkeypatch.setenv("OPENCODE_DOCKER_CPUSET", "52-59")
    monkeypatch.setattr(runner, "_run", fake_run)

    with DockerTask("example:latest", "org__repo-1"):
        pass

    start = commands[0]
    assert start[start.index("--cpuset-cpus") + 1] == "52-59"


def test_docker_task_reconciles_client_timeout_after_container_creation(monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append((command, kwargs))
        if command[:3] == ["docker", "run", "-d"]:
            raise subprocess.TimeoutExpired(command, 120)
        if command[:2] == ["docker", "inspect"]:
            return type("Result", (), {"returncode": 0, "stdout": "running\n"})()
        return type("Result", (), {"returncode": 0, "stdout": ""})()

    monkeypatch.setenv("OPENCODE_CONTAINER_RUN_ID", "test-run")
    monkeypatch.setenv("OPENCODE_CONTAINER_SWEEP_ID", "test-sweep")
    monkeypatch.setattr(runner, "_run", fake_run)

    with DockerTask("example:latest", "org__repo-timeout") as task:
        assert task.started is True

    assert any(
        command[:2] == ["docker", "inspect"] for command, _ in commands
    )
    remove = [command for command, _ in commands if command[:3] == ["docker", "rm", "-f"]]
    assert len(remove) == 1
    start = commands[0][0]
    assert "opencode-run-id=test-run" in start
    assert "opencode-sweep-id=test-sweep" in start


def test_docker_task_removes_container_when_timeout_container_is_absent(monkeypatch):
    commands = []

    def fake_run(command, **kwargs):
        commands.append(command)
        if command[:3] == ["docker", "run", "-d"]:
            raise subprocess.TimeoutExpired(command, 120)
        if command[:2] == ["docker", "inspect"]:
            return type("Result", (), {"returncode": 1, "stdout": ""})()
        return type("Result", (), {"returncode": 0, "stdout": ""})()

    monkeypatch.setattr(runner, "_run", fake_run)

    try:
        with DockerTask("example:latest", "org__repo-absent"):
            raise AssertionError("container startup should fail")
    except subprocess.TimeoutExpired:
        pass

    assert any(command[:2] == ["docker", "inspect"] for command in commands)
    assert any(command[:3] == ["docker", "rm", "-f"] for command in commands)


def test_expected_image_uses_swebench_double_underscore_token():
    assert expected_image("django__django-10914") == "swebench/sweb.eval.x86_64.django_1776_django-10914:latest"


def test_local_archive_finds_double_underscore_name(tmp_path):
    archive = tmp_path / "sweb.eval.x86_64.django__django-10914.tar"
    archive.touch()
    assert find_image_archive("django__django-10914", tmp_path) == archive


def test_load_instances_supports_local_parquet_dataset_repo(tmp_path):
    from datasets import Dataset

    data_dir = tmp_path / "data"
    data_dir.mkdir()
    Dataset.from_list(
        [
            {"instance_id": "org__repo-1", "problem_statement": "fix one"},
            {"instance_id": "org__repo-2", "problem_statement": "fix two"},
        ]
    ).to_parquet(data_dir / "test-00000-of-00001.parquet")

    instances = load_instances(str(tmp_path), "test", {"org__repo-2"})

    assert instances == [{"instance_id": "org__repo-2", "problem_statement": "fix two"}]


def test_predictions_match_mini_swe_agent_keyed_format(tmp_path):
    output = tmp_path / "preds.json"
    write_predictions(
        output,
        [
            {
                "instance_id": "org__repo-1",
                "model_name_or_path": "opencode-team",
                "model_patch": "diff",
            }
        ],
    )
    assert json.loads(output.read_text()) == {
        "org__repo-1": {
            "instance_id": "org__repo-1",
            "model_name_or_path": "opencode-team",
            "model_patch": "diff",
        }
    }


def test_aggregate_results_combines_task_traces(tmp_path):
    for instance_id, latency, matched in (("org__repo-1", 1.0, True), ("org__repo-2", 3.0, False)):
        task_dir = tmp_path / instance_id
        task_dir.mkdir()
        (task_dir / "trace.json").write_text(
            json.dumps(
                {
                    "requests": [
                        {
                            "model": "qwen",
                            "opencode_agent": "swe-lead",
                            "endpoint": "lead",
                            "usage": {
                                "prompt_tokens": 10,
                                "completion_tokens": 2,
                                "prompt_tokens_details": {"cached_tokens": 5},
                            },
                            "timing": {
                                "latency_seconds": latency,
                                "started_at_unix_seconds": (
                                    100.0 if instance_id.endswith("1") else 100.5
                                ),
                                "finished_at_unix_seconds": (
                                    101.0 if instance_id.endswith("1") else 103.5
                                ),
                            },
                            "context": {"transition": "append_only"},
                            "replay": {"matched": matched, "repaired": not matched},
                            "semantic_terminal_events": (
                                [
                                    {
                                        "scope_release": "CMM_SESSION_CLOSED",
                                        "component_retirement_authorized": False,
                                        "protected_application_ids": ["sibling"],
                                        "cross_root_protection": True,
                                        "cmm_close_seconds": 0.02,
                                    }
                                ]
                                if instance_id.endswith("1")
                                else []
                            ),
                        }
                    ]
                }
            )
        )
    results = [
        {
            "instance_id": "org__repo-1",
            "model_patch": "diff",
            "error": None,
            "stats": {"wall_seconds": 2, "request_count": 1},
        },
        {
            "instance_id": "org__repo-2",
            "model_patch": "",
            "error": "failed",
            "stats": {"wall_seconds": 4, "request_count": 1},
        },
    ]

    summary = aggregate_results(tmp_path / "summary.json", results, tmp_path, 4.0, 2)

    assert summary["task_count"] == 2
    assert summary["successful_task_count"] == 1
    assert summary["request_count"] == 2
    assert summary["prompt_tokens"] == 20
    assert summary["cache_hit_rate"] == 0.5
    assert summary["completion_tokens_per_wall_second"] == 1
    assert summary["latency_seconds"]["p50"] == 1
    assert summary["latency_seconds"]["p95"] == 3
    assert summary["trajectory_wall_seconds"] == {
        "sample_count": 2,
        "mean": 3,
        "p50": 2,
        "p90": 4,
        "p95": 4,
        "p99": 4,
    }
    assert summary["replay"]["matched_count"] == 1
    assert summary["replay"]["repaired_count"] == 1
    assert summary["per_endpoint"]["lead"]["requests"] == 2
    assert summary["per_endpoint"]["lead"]["cached_prompt_tokens"] == 10
    assert summary["per_endpoint"]["lead"]["cache_hit_rate"] == 0.5
    assert summary["client_inflight_requests"]["all_endpoints"]["peak"] == 2
    assert summary["semantics"]["terminal_event_count"] == 1
    assert summary["semantics"]["component_retirement_forbidden_count"] == 1
    assert summary["semantics"][
        "decisions_with_cross_root_or_continuation_protection"
    ] == 1
    assert summary["semantics"]["decisions_with_cross_root_protection"] == 1
