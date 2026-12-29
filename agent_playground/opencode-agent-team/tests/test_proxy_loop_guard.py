from opencode_agent_team.backend import BackendLifecycle
from opencode_agent_team.proxy import ProxySettings, TraceRecorder
from opencode_agent_team.replay import ReplayController


def _settings(tmp_path, *, limit=3):
    return ProxySettings(
        "http://127.0.0.1:1/v1",
        "secret",
        BackendLifecycle("vllm"),
        TraceRecorder(tmp_path / "trace.json", "task"),
        ReplayController(None),
        identical_response_limit=limit,
    )


def test_identical_assistant_tool_calls_trip_the_proxy_fuse(tmp_path):
    settings = _settings(tmp_path)
    assistant = {
        "content": "Retry the check.",
        "tool_calls": [
            {
                "type": "function",
                "function": {
                    "name": "bash",
                    "arguments": '{"command":"cd /testbed && python3 -m pytest"}',
                },
            }
        ],
    }

    assert settings.observe_assistant_response("reviewer-session", assistant) is None
    assert settings.observe_assistant_response("reviewer-session", assistant) is None
    result = settings.observe_assistant_response("reviewer-session", assistant)

    assert result == {
        "kind": "identical_assistant_response",
        "session_id": "reviewer-session",
        "consecutive_repetitions": 3,
        "limit": 3,
        "error": (
            "probable inference loop: session 'reviewer-session' produced "
            "the identical assistant response 3 consecutive times"
        ),
    }
    assert settings.fatal_replay_event.is_set()
    assert "RepeatedAssistantResponseError" in settings.fatal_replay_errors[-1]


def test_different_response_resets_the_consecutive_count(tmp_path):
    settings = _settings(tmp_path, limit=2)

    assert settings.observe_assistant_response("session", {"content": "one"}) is None
    assert settings.observe_assistant_response("session", {"content": "two"}) is None
    assert not settings.fatal_replay_event.is_set()
    result = settings.observe_assistant_response("session", {"content": "two"})

    assert result is not None
    assert result["consecutive_repetitions"] == 2


def test_response_runs_are_isolated_per_session(tmp_path):
    settings = _settings(tmp_path, limit=2)
    assistant = {"content": "same"}

    assert settings.observe_assistant_response("first", assistant) is None
    assert settings.observe_assistant_response("second", assistant) is None
    assert not settings.fatal_replay_event.is_set()
