from opencode_agent_team.backend import BackendLifecycle
from opencode_agent_team.proxy import (
    ProxyRoute,
    ProxySettings,
    TraceRecorder,
    _assistant_from_sse,
    _context_snapshot,
    _QuietThreadingHTTPServer,
)
from opencode_agent_team.replay import ReplayController


def test_context_transition_detects_append_only():
    first, fingerprints = _context_snapshot([{"role": "user", "content": "one"}], None)
    second, _ = _context_snapshot(
        [{"role": "user", "content": "one"}, {"role": "assistant", "content": "two"}],
        fingerprints,
    )

    assert first["transition"] == "first_request"
    assert second["transition"] == "append_only"
    assert second["common_prefix_messages"] == 1


def test_context_transition_detects_prefix_rewrite_or_trim():
    _, fingerprints = _context_snapshot(
        [{"role": "system", "content": "old"}, {"role": "user", "content": "one"}],
        None,
    )
    changed, _ = _context_snapshot([{"role": "system", "content": "summary"}], fingerprints)

    assert changed["transition"] == "rewritten_or_trimmed"
    assert changed["common_prefix_messages"] == 0
    assert changed["previous_messages_removed_or_changed"] == 2


def test_sglang_timing_is_loaded_from_stream_extension():
    raw = (
        b'data: {"choices":[{"delta":{"content":"ok"}}]}\n\n'
        b'data: {"choices":[],"usage":{"prompt_tokens":2},"sglext":{"timing":{"prefill":0.25}}}\n\n'
        b"data: [DONE]\n\n"
    )
    assistant, usage, timing = _assistant_from_sse(raw)
    assert assistant == {"content": "ok"}
    assert usage == {"prompt_tokens": 2}
    assert timing == {"prefill": 0.25}


def test_proxy_route_prefers_role_then_model_then_default(tmp_path):
    default = BackendLifecycle("openai")
    role_route = ProxyRoute("role", "http://role/v1", BackendLifecycle("sglang"))
    model_route = ProxyRoute("model", "http://model/v1", BackendLifecycle("vllm"))
    settings = ProxySettings(
        "http://default/v1",
        "secret",
        default,
        TraceRecorder(tmp_path / "trace.json", "task"),
        ReplayController(None),
        routes_by_role={"swe-lead": role_route},
        routes_by_model={"qwen": model_route},
    )

    assert settings.route("swe-lead", "qwen") is role_route
    assert settings.route("reviewer", "qwen") is model_route
    assert settings.route("reviewer", "unknown").name == "default"


def test_resource_scope_bindings_join_continuations_to_component_cmms(tmp_path):
    parent = BackendLifecycle(
        "ours", "http://parent", session_scope="application_continuation"
    )
    child = BackendLifecycle(
        "ours", "http://child", session_scope="application_continuation"
    )
    parent._application_sessions = {"parent-app": "parent-session"}
    child._application_sessions = {
        "child-b": "child-session-b",
        "child-a": "child-session-a",
    }
    settings = ProxySettings(
        "http://default/v1",
        "secret",
        BackendLifecycle("openai"),
        TraceRecorder(tmp_path / "trace.json", "task"),
        ReplayController(None),
        routes_by_role={
            "swe-lead": ProxyRoute(
                "parent", "http://parent/v1", parent, component_id="llm:parent:kv"
            ),
            "reviewer": ProxyRoute(
                "child", "http://child/v1", child, component_id="llm:child:kv"
            ),
        },
    )

    assert settings.resource_scope_bindings() == {
        "default": [],
        "llm:child:kv": [
            {
                "application_continuation_id": "child-a",
                "backend_session_id": "child-session-a",
            },
            {
                "application_continuation_id": "child-b",
                "backend_session_id": "child-session-b",
            },
        ],
        "llm:parent:kv": [
            {
                "application_continuation_id": "parent-app",
                "backend_session_id": "parent-session",
            }
        ],
    }


def test_trace_summary_reports_cache_rate_per_model_and_agent(tmp_path):
    recorder = TraceRecorder(tmp_path / "trace.json", "task")
    recorder.add(
        {
            "model": "qwen",
            "opencode_agent": "swe-lead",
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 2,
                "prompt_tokens_details": {"cached_tokens": 6},
            },
            "timing": {"latency_seconds": 1},
        }
    )

    summary = recorder.finish()

    assert summary["per_model"]["qwen"]["cache_hit_rate"] == 0.6
    assert summary["per_agent"]["swe-lead"]["cache_hit_rate"] == 0.6


def test_proxy_server_suppresses_expected_client_disconnect_traceback(capsys):
    server = object.__new__(_QuietThreadingHTTPServer)

    try:
        raise ConnectionResetError(104, "connection reset by peer")
    except ConnectionResetError:
        server.handle_error(None, ("127.0.0.1", 1234))

    assert capsys.readouterr().err == ""
