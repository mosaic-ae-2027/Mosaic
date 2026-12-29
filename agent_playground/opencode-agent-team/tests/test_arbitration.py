from __future__ import annotations

from pathlib import Path

from opencode_agent_team.launch import build_launch_plan
from opencode_agent_team.proxy import _arbitration_from_headers


def _base_config() -> dict:
    return {
        "log_dir": "logs",
        "engines": {
            "main-8b": {
                "kind": "sglang",
                "start": False,
                "check_health": True,
                "served_model_name": "/models/Qwen3-8B",
                "host": "127.0.0.1",
                "port": 8000,
                "arbiter": {
                    "enabled": True,
                    "port": 9300,
                    "gpu_key": "main-8b",
                    "config": "arb-8b.json",
                },
            },
            "subagent-4b": {
                "kind": "sglang",
                "start": False,
                "check_health": True,
                "served_model_name": "/models/Qwen3-4B",
                "host": "127.0.0.1",
                "port": 8001,
                "arbiter": {
                    "enabled": True,
                    "port": 9301,
                    "gpu_key": "subagent-4b",
                    "backends": ["http://127.0.0.1:8001/v1"],
                },
            },
        },
        "roles": {
            "swe-lead": "main-8b",
            "investigator": "subagent-4b",
            "patch-planner": "subagent-4b",
            "reviewer": "subagent-4b",
        },
    }


def test_arbiter_service_launched_and_endpoint_rewritten(tmp_path):
    plan = build_launch_plan(_base_config(), tmp_path)
    names = [s.name for s in plan.services]
    # Two health-checked externals + two arbiter services.
    assert "arbiter-main-8b" in names
    assert "arbiter-subagent-4b" in names

    # Inference now routes through the arbiter; other engine planes untouched.
    assert plan.endpoint_config["endpoints"]["main-8b"]["base_url"] == "http://127.0.0.1:9300/v1"
    assert plan.endpoint_config["endpoints"]["subagent-4b"]["base_url"] == "http://127.0.0.1:9301/v1"
    # Backend stays a transparent openai passthrough (kind mapped from sglang).
    assert plan.endpoint_config["endpoints"]["subagent-4b"]["backend"] == "sglang"


def test_arbiter_command_defaults(tmp_path):
    plan = build_launch_plan(_base_config(), tmp_path)
    arb = next(s for s in plan.services if s.name == "arbiter-subagent-4b")
    cmd = arb.command
    assert "--backends" in cmd
    # Default backends = the engine's own base_url when not explicitly listed.
    assert cmd[cmd.index("--backends") + 1] == "http://127.0.0.1:8001/v1"
    assert cmd[cmd.index("--gpu-key") + 1] == "subagent-4b"
    assert cmd[cmd.index("--port") + 1] == "9301"
    assert arb.health_url == "http://127.0.0.1:9301/health"


def test_arbiter_config_path_resolved_relative_to_config_dir(tmp_path):
    plan = build_launch_plan(_base_config(), tmp_path)
    arb = next(s for s in plan.services if s.name == "arbiter-main-8b")
    cmd = arb.command
    assert "--config" in cmd
    assert cmd[cmd.index("--config") + 1] == str(tmp_path / "arb-8b.json")


def test_arbiter_disabled_leaves_endpoint_direct(tmp_path):
    cfg = _base_config()
    cfg["engines"]["main-8b"]["arbiter"]["enabled"] = False
    plan = build_launch_plan(cfg, tmp_path)
    assert "arbiter-main-8b" not in [s.name for s in plan.services]
    # Direct engine endpoint, not the arbiter port.
    assert plan.endpoint_config["endpoints"]["main-8b"]["base_url"] == "http://127.0.0.1:8000/v1"


def test_arbitration_header_extraction():
    class _Headers(dict):
        pass

    headers = _Headers(
        {
            "X-Arbiter-Slack-S": "1.25",
            "x-arbiter-on-time": "1",
            "x-arbiter-dispatch-ordinal": "3",
            "Content-Type": "application/json",
        }
    )
    parsed = _arbitration_from_headers(headers)
    assert parsed == {
        "slack_s": "1.25",
        "on_time": "1",
        "dispatch_ordinal": "3",
    }


def test_arbitration_header_extraction_none_when_absent():
    assert _arbitration_from_headers({"Content-Type": "application/json"}) is None
