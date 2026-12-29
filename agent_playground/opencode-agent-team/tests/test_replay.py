import json

import pytest

from opencode_agent_team.replay import (
    ReplayController,
    ReplayTarget,
    canonical_message,
    canonical_replay_message,
)


def test_text_replay_uses_backend_specific_constraints():
    target = ReplayTarget(canonical_message({"content": "a+b"}), {"content": "a+b"})
    replay = ReplayController(None)

    assert replay.constrain({}, target, "sglang")["ebnf"] == 'root ::= "a+b"'
    assert replay.constrain({}, target, "sglang")["ignore_eos"] is True
    assert replay.constrain({}, target, "vllm")["structured_outputs"]["grammar"] == 'root ::= "a+b"'
    assert replay.constrain({}, target, "continuum")["guided_grammar"] == 'root ::= "a+b"'
    with pytest.raises(ValueError, match="constrained-decoding"):
        replay.constrain({}, target, "openai")


def test_reasoning_replay_combines_split_and_unsplit_content():
    expected = {"reasoning_content": "think:", "content": "answer"}
    actual = {"content": "think:answer"}
    replay = ReplayController(None)
    target = ReplayTarget(canonical_message(expected), expected)

    constrained = replay.constrain({}, target, "sglang")

    assert constrained["ebnf"] == 'root ::= "think:answer"'
    assert constrained["separate_reasoning"] is False
    assert replay.compare(target, actual)["matched"] is True
    assert canonical_replay_message(expected) == canonical_replay_message(actual)


def test_replay_ignores_repeated_transport_terminators():
    expected = {"content": "answer<|im_end|>"}
    actual = {"content": "answer<|im_end|><|endoftext|><|im_end|>"}
    assert canonical_replay_message(expected) == canonical_replay_message(actual)


def test_replay_compares_tool_arguments_by_json_semantics():
    expected = {
        "content": "run",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "write", "arguments": '{"filePath": "/tmp/a", "content": "x"}'},
            }
        ],
    }
    actual = {
        "content": "run",
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "write", "arguments": '{"content":"x","filePath":"/tmp/a"}'},
            }
        ],
    }

    assert canonical_replay_message(expected) == canonical_replay_message(actual)


def test_replay_compares_double_encoded_tool_arguments_by_json_semantics():
    expected = {
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "task", "arguments": '{"description": "Plan", "prompt": "fix"}'},
            }
        ],
    }
    actual = {
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "task", "arguments": '"{\\"prompt\\": \\"fix\\", \\"description\\": \\"Plan\\"}"'},
            }
        ],
    }

    assert canonical_replay_message(expected) == canonical_replay_message(actual)


def test_tool_replay_constrains_name_and_arguments():
    assistant = {
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "bash", "arguments": json.dumps({"command": "pytest -q"})},
            }
        ]
    }
    target = ReplayTarget(canonical_message(assistant), assistant)
    body = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "bash", "parameters": {"type": "object"}},
            }
        ]
    }
    result = ReplayController(None).constrain(body, target, "vllm")

    assert result["tool_choice"]["function"]["name"] == "bash"
    assert result["tools"][0]["function"]["parameters"]["properties"]["command"]["const"] == "pytest -q"
    assert result["stream"] is False


def test_sglang_parallel_tool_replay_constrains_all_calls_and_reasoning():
    assistant = {
        "reasoning_content": "delegate",
        "content": "now",
        "tool_calls": [
            {
                "id": "call_1",
                "type": "function",
                "function": {"name": "task", "arguments": json.dumps({"agent": "investigator"})},
            },
            {
                "id": "call_2",
                "type": "function",
                "function": {"name": "task", "arguments": json.dumps({"agent": "planner"})},
            },
        ],
    }
    target = ReplayTarget(canonical_message(assistant), assistant)
    body = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "task", "parameters": {"type": "object"}},
            }
        ]
    }

    result = ReplayController(None).constrain(body, target, "sglang")

    assert result["parallel_tool_calls"] is True
    assert result["tool_choice"] == "auto"
    assert result["separate_reasoning"] is False
    assert result["ebnf"].count("<tool_call>") == 2
    assert '\\"agent\\":\\"investigator\\"' in result["ebnf"]
    assert '\\"agent\\":\\"planner\\"' in result["ebnf"]


def test_sglang_replays_hallucinated_tool_and_non_object_arguments():
    assistant = {
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "python -m pytest", "arguments": "not-json"},
            }
        ]
    }
    target = ReplayTarget(canonical_message(assistant), assistant)
    body = {
        "tools": [
            {
                "type": "function",
                "function": {"name": "bash", "parameters": {"type": "object"}},
            }
        ]
    }

    constrained = ReplayController(None).constrain(body, target, "sglang")

    assert '\\"name\\":\\"python -m pytest\\"' in constrained["ebnf"]
    assert '\\"arguments\\":\\"not-json\\"' in constrained["ebnf"]
    with pytest.raises(TypeError, match="JSON-object arguments"):
        ReplayController(None).constrain(body, target, "vllm")


def test_vllm_rejects_replay_tool_missing_from_current_schema():
    assistant = {
        "tool_calls": [
            {
                "type": "function",
                "function": {"name": "edit", "arguments": "{}"},
            }
        ]
    }
    target = ReplayTarget(canonical_message(assistant), assistant)

    with pytest.raises(ValueError, match="'edit' is not available"):
        ReplayController(None).constrain({"tools": []}, target, "vllm")


def test_canonical_tool_replay_ignores_transport_call_id():
    left = {"tool_calls": [{"id": "call_old", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}
    right = {"tool_calls": [{"id": "call_new", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]}
    assert canonical_message(left) == canonical_message(right)
    assert canonical_replay_message(left) == canonical_replay_message(right)


def test_replay_trace_load_and_mismatch_metadata(tmp_path):
    assistant = {"content": "expected"}
    trace = tmp_path / "trace.json"
    trace.write_text(json.dumps({"requests": [{"assistant": assistant, "raw_content": canonical_message(assistant)}]}))
    replay = ReplayController(trace)

    target = replay.next()
    comparison = replay.compare(target, {"content": "different"})
    assert not comparison["matched"]
    assert comparison["expected_sha256"] != comparison["actual_sha256"]


def test_replay_trace_skips_recorded_upstream_failures(tmp_path):
    assistant = {"content": "recovered"}
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "requests": [
                    {"opencode_agent": "swe-lead", "error": "HTTP 503"},
                    {
                        "opencode_agent": "swe-lead",
                        "assistant": assistant,
                        "raw_content": canonical_message(assistant),
                    },
                ]
            }
        )
    )

    replay = ReplayController(trace)

    assert replay.completion_status()["total"] == 1
    assert replay.next("swe-lead").assistant == assistant


def test_role_lanes_are_independent_and_only_advance_on_commit(tmp_path):
    trace = tmp_path / "trace.json"
    trace.write_text(
        json.dumps(
            {
                "requests": [
                    {"opencode_agent": "swe-lead", "assistant": {"content": "lead-1"}},
                    {"opencode_agent": "investigator", "assistant": {"content": "investigate-1"}},
                    {"opencode_agent": "swe-lead", "assistant": {"content": "lead-2"}},
                ]
            }
        )
    )
    replay = ReplayController(trace)

    investigator = replay.next("investigator")
    lead = replay.next("swe-lead")
    assert investigator.assistant["content"] == "investigate-1"
    assert lead.assistant["content"] == "lead-1"

    # A failed/retried request sees the same target until the successful response commits it.
    assert replay.next("swe-lead") is lead
    replay.commit(lead, "swe-lead")
    assert replay.next("swe-lead").assistant["content"] == "lead-2"

    status = replay.completion_status()
    assert status["consumed"] == 1
    assert status["total"] == 3
    assert status["per_role"]["investigator"]["remaining"] == 1
    assert replay.completion_error() == (
        "replay incomplete: consumed 1/3 targets; 2 remaining "
        "(investigator=1, swe-lead=1)"
    )

    replay.commit(investigator, "investigator")
    replay.commit(replay.next("swe-lead"), "swe-lead")
    assert replay.completion_status()["complete"] is True
    assert replay.completion_error() is None


def test_restore_payload_uses_captured_parallel_call_identity():
    expected = {
        "reasoning_content": "delegate",
        "content": None,
        "tool_calls": [
            {
                "id": "call_investigator",
                "type": "function",
                "function": {"name": "task", "arguments": '{"subagent_type":"investigator"}'},
            },
            {
                "id": "call_planner",
                "type": "function",
                "function": {"name": "task", "arguments": '{"subagent_type":"patch-planner"}'},
            },
        ],
    }
    actual = {
        "choices": [
            {
                "finish_reason": "stop",
                "message": {
                    "content": "delegate",
                    "tool_calls": [
                        {**expected["tool_calls"][0], "id": "generated_1", "index": 6},
                        {**expected["tool_calls"][1], "id": "generated_2", "index": 6},
                    ],
                },
            }
        ]
    }

    ReplayController(None).restore_payload(
        ReplayTarget(canonical_message(expected), expected),
        actual,
    )

    choice = actual["choices"][0]
    assert choice["finish_reason"] == "tool_calls"
    assert choice["message"]["tool_calls"] == expected["tool_calls"]
    assert all("index" not in call for call in choice["message"]["tool_calls"])
