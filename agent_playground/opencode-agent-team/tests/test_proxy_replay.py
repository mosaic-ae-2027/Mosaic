import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
import requests

from opencode_agent_team.backend import BackendLifecycle
from opencode_agent_team.proxy import ProxySettings, RecordingProxy, TraceRecorder
from opencode_agent_team.replay import ReplayController, canonical_message


@pytest.fixture(autouse=True)
def _localhost_no_proxy(monkeypatch):
    monkeypatch.setenv("NO_PROXY", "127.0.0.1,localhost")
    monkeypatch.setenv("no_proxy", "127.0.0.1,localhost")


class _FakeUpstream:
    def __init__(self, content):
        self.content = content
        self.requests = []

        owner = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def do_POST(self):
                length = int(self.headers["Content-Length"])
                owner.requests.append(json.loads(self.rfile.read(length)))
                message = (
                    {"role": "assistant", **owner.content}
                    if isinstance(owner.content, dict)
                    else {"role": "assistant", "content": owner.content}
                )
                payload = json.dumps(
                    {
                        "id": "fake",
                        "model": "model",
                        "choices": [
                            {
                                "message": message,
                                "finish_reason": "stop",
                            }
                        ],
                        "usage": {"prompt_tokens": 2, "completion_tokens": 1},
                    }
                ).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def base_url(self):
        return f"http://127.0.0.1:{self.server.server_address[1]}/v1"

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join()


def _trace(path, expected):
    path.write_text(
        json.dumps(
            {
                "requests": [
                    {
                        "assistant": {"content": expected},
                        "raw_content": canonical_message({"content": expected}),
                    }
                ]
            }
        )
    )


def _request(proxy):
    return requests.post(
        f"http://127.0.0.1:{proxy.port}/v1/chat/completions",
        headers={"X-Session-Id": "ses_test"},
        json={
            "model": "model",
            "messages": [{"role": "user", "content": "test"}],
            "stream": True,
        },
        timeout=10,
    )


def test_replay_calls_real_backend_constrains_and_returns_through_normal_wire(tmp_path):
    trace = tmp_path / "source.json"
    _trace(trace, "fixed")
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    with _FakeUpstream("fixed") as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("vllm"),
            recorder,
            ReplayController(trace),
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            response = _request(proxy)

    assert response.status_code == 200
    assert "data:" in response.text
    assert upstream.requests[0]["stream"] is False
    assert "grammar" in upstream.requests[0]["structured_outputs"]
    assert recorder.requests[0]["replay"]["matched"] is True
    timing = recorder.requests[0]["timing"]
    assert timing["started_at_monotonic_ns"] > 0
    assert timing["finished_at_monotonic_ns"] >= timing["started_at_monotonic_ns"]


def test_replay_accepts_combined_reasoning_and_restores_split_wire_shape(tmp_path):
    trace = tmp_path / "source.json"
    assistant = {"reasoning_content": "think:", "content": "fixed"}
    trace.write_text(json.dumps({"requests": [{"assistant": assistant, "raw_content": canonical_message(assistant)}]}))
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    with _FakeUpstream({"content": "think:fixed"}) as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("sglang"),
            recorder,
            ReplayController(trace),
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            response = _request(proxy)

    assert response.status_code == 200
    assert recorder.requests[0]["replay"]["matched"] is True
    assert upstream.requests[0]["ebnf"] == 'root ::= "think:fixed"'
    assert upstream.requests[0]["separate_reasoning"] is False
    assert '"content": "fixed"' in response.text
    assert '"reasoning_content": "think:"' in response.text


def test_replay_accepts_qwen_tool_call_blocks_as_tool_calls(tmp_path):
    trace = tmp_path / "source.json"
    assistant = {
        "content": "Good, write it.",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "write", "arguments": '{"filePath": "/tmp/a", "content": "x"}'},
            }
        ],
    }
    trace.write_text(json.dumps({"requests": [{"assistant": assistant, "raw_content": canonical_message(assistant)}]}))
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    qwen_content = (
        'Good, write it.<tool_call>\n'
        '{"name":"write","arguments":{"content":"x","filePath":"/tmp/a"}}'
        "\n</tool_call>"
    )
    with _FakeUpstream({"content": qwen_content}) as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("sglang"),
            recorder,
            ReplayController(trace),
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            response = _request(proxy)

    assert response.status_code == 200
    assert recorder.requests[0]["replay"]["matched"] is True
    assert recorder.requests[0]["assistant"]["tool_calls"][0]["function"]["name"] == "write"


def test_replay_mismatch_is_structured_and_not_returned_to_agent(tmp_path):
    trace = tmp_path / "source.json"
    _trace(trace, "expected")
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    with _FakeUpstream("different") as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("vllm"),
            recorder,
            ReplayController(trace),
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            response = _request(proxy)

    assert len(upstream.requests) == 1
    assert response.status_code == 502
    assert recorder.requests[0]["replay"]["matched"] is False
    assert recorder.requests[0]["replay"]["expected_sha256"] != recorder.requests[0]["replay"]["actual_sha256"]
    assert "replay mismatch" in recorder.requests[0]["error"]
    assert settings.fatal_replay_event.is_set()
    assert "ReplayMismatchError" in settings.fatal_replay_errors[0]


def test_continue_on_replay_mismatch_advances_to_the_next_target(tmp_path):
    trace = tmp_path / "source.json"
    trace.write_text(
        json.dumps(
            {
                "requests": [
                    {"assistant": {"content": "first target"}},
                    {"assistant": {"content": "second target"}},
                ]
            }
        )
    )
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    replay = ReplayController(trace, stop_on_mismatch=False)
    with _FakeUpstream("backend mismatch") as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("vllm"),
            recorder,
            replay,
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            first = _request(proxy)
            after_first = replay.completion_status()
            second = _request(proxy)

    assert first.status_code == 200
    assert second.status_code == 200
    assert "first target" in first.text
    assert "second target" in second.text
    assert "backend mismatch" not in first.text
    assert "backend mismatch" not in second.text
    assert after_first["consumed"] == 1
    assert after_first["remaining"] == 1
    assert replay.completion_status()["complete"] is True
    assert all(record["replay"]["matched"] is False for record in recorder.requests)
    assert all(record["replay"]["repaired"] is True for record in recorder.requests)
    assert not settings.fatal_replay_event.is_set()
    assert upstream.requests[0]["structured_outputs"] != upstream.requests[1]["structured_outputs"]


def test_continue_on_parallel_tool_mismatch_restores_all_captured_calls(tmp_path):
    trace = tmp_path / "source.json"
    expected = {
        "content": "Run both checks.",
        "tool_calls": [
            {
                "id": "call_test",
                "type": "function",
                "function": {"name": "bash", "arguments": '{"command":"pytest"}'},
            },
            {
                "id": "call_diff",
                "type": "function",
                "function": {"name": "git diff", "arguments": "{}"},
            },
        ],
    }
    trace.write_text(json.dumps({"requests": [{"assistant": expected}]}))
    actual = {"content": expected["content"], "tool_calls": [expected["tool_calls"][0]]}
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    replay = ReplayController(trace, stop_on_mismatch=False)

    with _FakeUpstream(actual) as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("sglang"),
            recorder,
            replay,
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            response = _request(proxy)

    assert response.status_code == 200
    assert replay.completion_status()["complete"] is True
    assert recorder.requests[0]["replay"]["matched"] is False
    assert recorder.requests[0]["replay"]["repaired"] is True
    assert len(recorder.requests[0]["assistant"]["tool_calls"]) == 1
    assert '"name": "bash"' in response.text
    assert '"name": "git diff"' in response.text
    assert not settings.fatal_replay_event.is_set()


def test_unsupported_text_replay_fails_before_calling_backend(tmp_path):
    trace = tmp_path / "source.json"
    _trace(trace, "expected")
    recorder = TraceRecorder(tmp_path / "result.json", "task")
    with _FakeUpstream("expected") as upstream:
        settings = ProxySettings(
            upstream.base_url,
            "secret",
            BackendLifecycle("openai"),
            recorder,
            ReplayController(trace),
        )
        with RecordingProxy(settings, host="127.0.0.1") as proxy:
            response = _request(proxy)

    assert response.status_code == 502
    assert not upstream.requests
    assert "constrained-decoding backend" in recorder.requests[0]["error"]
    assert settings.fatal_replay_event.is_set()
