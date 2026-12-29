import signal

import pytest

from opencode_agent_team.launch import ServiceManager, build_launch_plan


def test_launcher_builds_sglang_and_thunderagent_services(tmp_path):
    plan = build_launch_plan(
        {
            "log_dir": "logs",
            "engines": {
                "lead": {
                    "kind": "sglang",
                    "model": "/models/qwen",
                    "served_model_name": "qwen",
                    "port": 8100,
                    "tensor_parallel_size": 2,
                    "gpu_ids": [0, 1],
                    "session_scope": "application_continuation",
                    "component_id": "llm:qwen:kv",
                    "thunderagent": {"enabled": True, "port": 9100},
                },
                "sub": {
                    "kind": "external",
                    "served_model_name": "deepseek",
                    "base_url": "http://remote/v1",
                    "backend": "vllm",
                    "wire_backend": "vllm",
                },
            },
            "roles": {
                "swe-lead": "lead",
                "investigator": "sub",
                "patch-planner": "sub",
                "reviewer": "sub",
            },
        },
        tmp_path,
    )

    assert [service.name for service in plan.services] == ["engine-lead", "thunderagent-lead"]
    assert "sglang.launch_server" in plan.services[0].command
    assert plan.services[0].env["CUDA_VISIBLE_DEVICES"] == "0,1"
    assert plan.services[1].command[1].endswith("opencode_agent_team/thunderagent_server.py")
    assert plan.services[1].command[plan.services[1].command.index("--backend-type") + 1] == "sglang"
    assert plan.endpoint_config["endpoints"]["lead"] == {
        "base_url": "http://127.0.0.1:9100/v1",
        "backend": "thunderagent",
        "admin_url": "http://127.0.0.1:9100",
        "session_admin_url": "http://127.0.0.1:8100",
        "session_scope": "application_continuation",
        "component_id": "llm:qwen:kv",
        "wire_backend": "sglang",
    }
    assert plan.role_models["swe-lead"] == "qwen"
    assert plan.role_models["reviewer"] == "deepseek"


def test_launcher_supports_explicit_custom_engine_command(tmp_path):
    plan = build_launch_plan(
        {
            "engines": {
                "ours": {
                    "kind": "ours",
                    "served_model_name": "custom",
                    "port": 30000,
                    "command": ["custom-server", "--port", "30000"],
                    "admin_url": "http://127.0.0.1:30000",
                    "session_scope": "application_continuation",
                    "component_id": "llm:qwen:kv",
                    "wire_backend": "sglang",
                }
            },
            "roles": {
                "swe-lead": "ours",
                "investigator": "ours",
                "patch-planner": "ours",
                "reviewer": "ours",
            },
        },
        tmp_path,
    )

    assert plan.services[0].command == ["custom-server", "--port", "30000"]
    assert plan.endpoint_config["endpoints"]["ours"]["backend"] == "ours"
    assert plan.endpoint_config["endpoints"]["ours"]["session_scope"] == (
        "application_continuation"
    )
    assert plan.endpoint_config["endpoints"]["ours"]["component_id"] == (
        "llm:qwen:kv"
    )


def test_launcher_can_wrap_a_prestarted_engine(tmp_path):
    plan = build_launch_plan(
        {
            "engines": {
                "qwen": {
                    "kind": "sglang",
                    "start": False,
                    "check_health": True,
                    "served_model_name": "qwen",
                    "port": 8000,
                    "thunderagent": {"enabled": True, "port": 8010},
                }
            },
            "roles": {
                "swe-lead": "qwen",
                "investigator": "qwen",
                "patch-planner": "qwen",
                "reviewer": "qwen",
            },
        },
        tmp_path,
    )

    assert [service.name for service in plan.services] == ["external-qwen", "thunderagent-qwen"]
    assert plan.services[0].command == []
    assert plan.services[0].health_url == "http://127.0.0.1:8000/health"


def test_launcher_can_disable_thunderagent_from_config(tmp_path):
    plan = build_launch_plan(
        {
            "engines": {
                "qwen": {
                    "kind": "sglang",
                    "start": False,
                    "served_model_name": "qwen",
                    "port": 8000,
                    "thunderagent": {"enabled": True, "port": 8010},
                }
            },
            "roles": {
                "swe-lead": "qwen",
                "investigator": "qwen",
                "patch-planner": "qwen",
                "reviewer": "qwen",
            },
        },
        tmp_path,
        thunderagent_enabled=False,
    )

    assert plan.services == []
    assert plan.endpoint_config["endpoints"]["qwen"]["base_url"] == "http://127.0.0.1:8000/v1"
    assert plan.endpoint_config["endpoints"]["qwen"]["backend"] == "sglang"


def test_launcher_direct_sglang_can_use_continuation_lifecycle_adapter(tmp_path):
    plan = build_launch_plan(
        {
            "engines": {
                "qwen": {
                    "kind": "sglang",
                    "backend": "ours",
                    "start": False,
                    "check_health": True,
                    "served_model_name": "qwen",
                    "host": "127.0.0.1",
                    "port": 8000,
                    "admin_url": "http://127.0.0.1:8000",
                    "session_scope": "application_continuation",
                    "component_id": "llm:qwen:kv",
                    "thunderagent": {"enabled": False},
                }
            },
            "roles": {
                "swe-lead": "qwen",
                "investigator": "qwen",
                "patch-planner": "qwen",
                "reviewer": "qwen",
            },
        },
        tmp_path,
    )

    assert [service.name for service in plan.services] == ["external-qwen"]
    assert plan.endpoint_config["endpoints"]["qwen"] == {
        "base_url": "http://127.0.0.1:8000/v1",
        "backend": "ours",
        "admin_url": "http://127.0.0.1:8000",
        "session_scope": "application_continuation",
        "component_id": "llm:qwen:kv",
        "wire_backend": "sglang",
    }


def test_launcher_can_override_thunderagent_python(tmp_path):
    plan = build_launch_plan(
        {
            "engines": {
                "qwen": {
                    "kind": "sglang",
                    "start": False,
                    "served_model_name": "qwen",
                    "port": 8000,
                    "thunderagent": {"enabled": False, "port": 8010},
                }
            },
            "roles": {
                "swe-lead": "qwen",
                "investigator": "qwen",
                "patch-planner": "qwen",
                "reviewer": "qwen",
            },
        },
        tmp_path,
        thunderagent_enabled=True,
        thunderagent_python="/opt/conda/envs/thunder/bin/python",
    )

    assert plan.services[0].name == "thunderagent-qwen"
    assert plan.services[0].command[0] == "/opt/conda/envs/thunder/bin/python"


def test_launcher_rejects_continuation_sessions_on_non_sglang_wrapper(tmp_path):
    config = {
        "engines": {
            "qwen": {
                "kind": "vllm",
                "start": False,
                "served_model_name": "qwen",
                "port": 8000,
                "session_scope": "application_continuation",
                "thunderagent": {"enabled": True, "port": 8010},
            }
        },
        "roles": {
            "swe-lead": "qwen",
            "investigator": "qwen",
            "patch-planner": "qwen",
            "reviewer": "qwen",
        },
    }

    with pytest.raises(ValueError, match="wrapped SGLang"):
        build_launch_plan(config, tmp_path)


def test_close_sweeps_process_group_after_shell_leader_has_exited(monkeypatch):
    class ExitedLeader:
        pid = 43210

        @staticmethod
        def poll():
            return 0

        @staticmethod
        def wait(timeout=None):
            return 0

    class Log:
        closed = False

        def close(self):
            self.closed = True

    killed = []
    monkeypatch.setattr(
        "opencode_agent_team.launch.os.killpg",
        lambda pgid, signum: killed.append((pgid, signum)),
    )
    manager = ServiceManager([], 1)
    log = Log()
    manager.processes = [(object(), ExitedLeader(), log)]
    manager.close()
    assert killed == [(43210, signal.SIGKILL)]
    assert log.closed is True


def test_wait_for_health_accepts_sglang_model_info_when_health_is_503(monkeypatch):
    class Response:
        def __init__(self, ok, status):
            self.ok = ok
            self.status_code = status

    calls = []

    def get(url, timeout):
        calls.append((url, timeout))
        if url.endswith("/health"):
            return Response(False, 503)
        return Response(True, 200)

    monkeypatch.setattr("opencode_agent_team.launch.requests.get", get)
    manager = ServiceManager([], 1)
    plan = type("Plan", (), {"health_url": "http://127.0.0.1:8000/health", "name": "static"})()
    manager._wait_for_health(plan)
    assert calls == [
        ("http://127.0.0.1:8000/health", 2),
        ("http://127.0.0.1:8000/get_model_info", 2),
    ]
