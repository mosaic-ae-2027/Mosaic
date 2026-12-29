from __future__ import annotations

import asyncio
import importlib.util
import json
import aiohttp
from contextlib import contextmanager
from pathlib import Path
from types import SimpleNamespace


MODULE_PATH = Path(__file__).resolve().parents[1] / "replay_agent_trace.py"


def _load_module():
    spec = importlib.util.spec_from_file_location("browsecomp_replay", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    module.FANOUT_SYSTEM_PROMPT = "system"
    module.ANSWER_DEADLINE_MSG = "deadline"
    module.format_query = lambda question, _template: question
    return module


class CallHooks:
    declared_component_ids = ("llm", "embedder", "vector-index")

    def __init__(self):
        self.calls = []
        self.routes = []

    def enter_route(self, **values):
        self.routes.append(("enter", values))

    def exit_route(self, **values):
        self.routes.append(("exit", values))

    @contextmanager
    def component_call(self, **values):
        self.calls.append(("enter", values))
        try:
            yield
        finally:
            self.calls.append(("exit", values))


class ProgramHooks:
    def __init__(self):
        self.events = []
        self.ordinal = 0

    def call_enter(self, **values):
        self.ordinal += 1
        self.events.append(("call_enter", values))
        return self.ordinal

    def scope_bound(self, **values):
        self.events.append(("scope_bound", values))

    def call_exit(self, **values):
        self.events.append(("call_exit", values))

    def continuation_closed(self, **values):
        self.events.append(("continuation_closed", values))

    def root_closed(self, root_id):
        self.events.append(("root_closed", {"root_id": root_id}))


def _args(call_hooks, program_hooks):
    return SimpleNamespace(
        ams_call_hooks=call_hooks,
        ams_program_hooks=program_hooks,
        ams_llm_component_id="llm",
        ams_retrieval_component_ids=("embedder", "vector-index"),
        session_aware=True,
        llm_url="http://llm/v1/chat/completions",
        faiss_url="http://faiss/api/v1/batch_search",
        faiss_protocol="batch_search",
        top_k=5,
        timeout=1.0,
        model="model",
        deadline_wave=32,
        constrain="off",
        constrain_max_chars=40000,
        cap_tokens=1024,
        no_tools=False,
        max_turns=0,
    )


def _record():
    first = {
        "wave_id": 0,
        "usage": {"completion_tokens": 10},
        "llm_output": "",
        "reasoning": "search",
        "searches": [
            {
                "query": "q",
                "docids": [],
                "scores": [],
                "retrieval_result": "",
                "call_id": "tool-1",
            }
        ],
        "tool_calls": [
            {"id": "tool-1", "name": "search", "arguments": '{"query":"q"}'}
        ],
    }
    final = {
        "wave_id": 1,
        "usage": {"completion_tokens": 4},
        "llm_output": "answer",
        "reasoning": "",
        "searches": [],
        "tool_calls": [],
    }
    return {
        "question_id": "q1",
        "session_id": "root-1",
        "question": "question",
        "trace_turns": [first, final],
        "num_searches": 1,
    }


def test_browsecomp_publishes_call_order_and_continuation_lifecycle(monkeypatch):
    module = _load_module()
    call_hooks = CallHooks()
    program_hooks = ProgramHooks()

    async def open_session(*_args, **_kwargs):
        return "scope-1"

    async def close_session(*_args, **_kwargs):
        return True

    replies = iter(
        [
            {
                "usage": {
                    "prompt_tokens": 100,
                    "completion_tokens": 10,
                    "prompt_tokens_details": {"cached_tokens": 20},
                }
            },
            {
                "usage": {
                    "prompt_tokens": 140,
                    "completion_tokens": 4,
                    "prompt_tokens_details": {"cached_tokens": 100},
                }
            },
        ]
    )

    async def post_json(*_args, **_kwargs):
        return 200, json.dumps(next(replies)).encode(), 1.0

    async def retrieval(*_args, **_kwargs):
        return 2.0

    monkeypatch.setattr(module, "open_session", open_session)
    monkeypatch.setattr(module, "close_session", close_session)
    monkeypatch.setattr(module, "post_json", post_json)
    monkeypatch.setattr(module, "_replay_retrieval_wave_untracked", retrieval)

    metrics = []
    asyncio.run(
        module.replay_session(
            object(), _record(), _args(call_hooks, program_hooks), metrics, 0.0, 0
        )
    )

    assert metrics[0]["success"] is True
    assert metrics[0]["llm_usage"] == {
        "prompt_tokens": 240,
        "cached_tokens": 120,
        "prefix_cache_hit_rate": 0.5,
    }
    entered_components = [
        values["component_ids"]
        for event, values in call_hooks.calls
        if event == "enter"
    ]
    assert entered_components == [
        ("llm",),
        ("embedder", "vector-index"),
        ("llm",),
    ]
    exits = [values for event, values in program_hooks.events if event == "call_exit"]
    assert [row["must_resume"] for row in exits] == [True, False]
    assert [row["completed_context_tokens"] for row in exits] == [110, 144]
    assert [event for event, _ in program_hooks.events][-2:] == [
        "continuation_closed",
        "root_closed",
    ]


def test_browsecomp_does_not_release_semantics_when_cmm_close_fails(monkeypatch):
    module = _load_module()
    call_hooks = CallHooks()
    program_hooks = ProgramHooks()
    record = _record()
    record["trace_turns"] = record["trace_turns"][-1:]

    async def open_session(*_args, **_kwargs):
        return "scope-1"

    async def close_session(*_args, **_kwargs):
        return False

    async def post_json(*_args, **_kwargs):
        body = {
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 4,
                "prompt_tokens_details": {"cached_tokens": 0},
            }
        }
        return 200, json.dumps(body).encode(), 1.0

    monkeypatch.setattr(module, "open_session", open_session)
    monkeypatch.setattr(module, "close_session", close_session)
    monkeypatch.setattr(module, "post_json", post_json)

    metrics = []
    asyncio.run(
        module.replay_session(
            object(), record, _args(call_hooks, program_hooks), metrics, 0.0, 0
        )
    )

    assert metrics[0]["success"] is False
    assert metrics[0]["error"] == "failed to close SGLang backend session"
    assert not any(
        event in {"continuation_closed", "root_closed"}
        for event, _ in program_hooks.events
    )


def test_browsecomp_without_session_does_not_leak_session_identity(monkeypatch):
    module = _load_module()
    args = _args(None, None)
    args.session_aware = False
    llm_payloads = []
    retrieval_session_ids = []
    replies = iter(
        [
            {"usage": {"prompt_tokens": 10, "completion_tokens": 2}},
            {"usage": {"prompt_tokens": 20, "completion_tokens": 2}},
        ]
    )

    async def open_session(*_args, **_kwargs):
        raise AssertionError("session-disabled replay opened a backend session")

    async def post_json(_session, _url, payload, _timeout):
        llm_payloads.append(payload)
        return 200, json.dumps(next(replies)).encode(), 1.0

    async def retrieval(
        _session, _args, _queries, component_session_id, ams_root_id
    ):
        retrieval_session_ids.append((component_session_id, ams_root_id))
        return 1.0

    monkeypatch.setattr(module, "open_session", open_session)
    monkeypatch.setattr(module, "post_json", post_json)
    monkeypatch.setattr(module, "replay_retrieval_wave", retrieval)

    metrics = []
    asyncio.run(
        module.replay_session(object(), _record(), args, metrics, 0.0, 0)
    )

    assert metrics[0]["success"] is True
    assert retrieval_session_ids == [(None, "root-1")]
    assert all("session_params" not in payload for payload in llm_payloads)


def test_retrieval_ams_hook_is_independent_of_component_session(monkeypatch):
    module = _load_module()
    call_hooks = CallHooks()
    args = _args(call_hooks, None)
    component_session_ids = []

    async def retrieval(_session, _args, _queries, session_id):
        component_session_ids.append(session_id)
        return 1.0

    monkeypatch.setattr(module, "_replay_retrieval_wave_untracked", retrieval)
    asyncio.run(
        module.replay_retrieval_wave(
            object(), args, ["query"], None, "root-1"
        )
    )

    assert component_session_ids == [None]
    assert [values["component_ids"] for event, values in call_hooks.calls
            if event == "enter"] == [("embedder", "vector-index")]
    assert [values["root_id"] for event, values in call_hooks.calls
            if event == "enter"] == ["root-1"]


def test_retrieval_retries_a_stale_keepalive_connection(monkeypatch):
    module = _load_module()
    attempts = 0

    async def post_json(*_args, **_kwargs):
        nonlocal attempts
        attempts += 1
        if attempts == 1:
            raise aiohttp.ClientOSError(104, "Connection reset by peer")
        return 200, json.dumps({"results": [[]]}).encode(), 1.0

    monkeypatch.setattr(module, "post_json", post_json)
    latency = asyncio.run(
        module._replay_retrieval_wave_untracked(
            object(), _args(None, None), ["query"], "root-1"
        )
    )

    assert attempts == 2
    assert latency >= 0


def test_browsecomp_bounds_retrieval_independently(monkeypatch):
    module = _load_module()
    active = 0
    maximum_active = 0

    async def post_retrieval_json(*_args, **_kwargs):
        nonlocal active, maximum_active
        active += 1
        maximum_active = max(maximum_active, active)
        await asyncio.sleep(0.01)
        active -= 1
        return 200, b"{}", 1.0

    monkeypatch.setattr(module, "post_retrieval_json", post_retrieval_json)
    args = _args(None, None)
    args.retrieval_sem = asyncio.Semaphore(2)

    async def exercise():
        await asyncio.gather(
            *[
                module.post_bounded_retrieval_json(object(), args, {"query": str(i)})
                for i in range(8)
            ]
        )

    asyncio.run(exercise())
    assert maximum_active == 2


def test_positive_rps_uses_fixed_even_absolute_deadlines():
    module = _load_module()

    assert module._fixed_even_arrival_deadline(100.0, 0, 0.01) == 100.0
    assert module._fixed_even_arrival_deadline(100.0, 1, 0.01) == 200.0
    assert module._fixed_even_arrival_deadline(100.0, 4, 0.01) == 500.0
    assert module._fixed_even_arrival_deadline(100.0, 4, -1.0) == 100.0
