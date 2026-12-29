from __future__ import annotations

import copy
import hashlib
import json
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def canonical_message(message: dict[str, Any]) -> str:
    clean = {key: message[key] for key in ("content", "reasoning_content") if message.get(key) not in (None, "")}
    if message.get("tool_calls"):
        # OpenAI-compatible servers may generate a fresh transport call id even when the model's
        # function name/arguments are exactly constrained. It is not model-semantic replay state.
        clean["tool_calls"] = [
            {
                "type": call.get("type") or "function",
                "function": {
                    "name": (call.get("function") or {}).get("name") or "",
                    "arguments": (call.get("function") or {}).get("arguments") or "",
                },
            }
            for call in message["tool_calls"]
        ]
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_tool_arguments(arguments: Any) -> str:
    if isinstance(arguments, str):
        raw = arguments
        for _ in range(3):
            try:
                parsed = json.loads(raw)
            except ValueError:
                return raw
            if isinstance(parsed, str) and parsed.lstrip().startswith(("{", "[")):
                raw = parsed
                continue
            arguments = parsed
            break
    return json.dumps(arguments, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def combined_text(message: dict[str, Any]) -> str:
    """Normalize split and unsplit reasoning responses to the same raw text."""
    return str(message.get("reasoning_content") or "") + str(message.get("content") or "")


def _normalized_replay_text(message: dict[str, Any]) -> str:
    text = combined_text(message)
    # Some servers append their chat-template terminator even when a captured
    # replay target already contains one. Strip any repeated transport suffixes.
    changed = True
    while changed:
        changed = False
        for suffix in ("<|im_end|>", "<|eot_id|>", "<|endoftext|>"):
            if text.endswith(suffix):
                text = text.removesuffix(suffix)
                changed = True
    # Qwen's tool parser strips normal text surrounding <tool_call> blocks.
    return text.strip() if message.get("tool_calls") else text


def canonical_replay_message(message: dict[str, Any]) -> str:
    """Canonical replay semantics, independent of reasoning field placement and call ids."""
    clean: dict[str, Any] = {}
    text = _normalized_replay_text(message)
    if text:
        clean["content"] = text
    if message.get("tool_calls"):
        clean["tool_calls"] = [
            {
                "type": call.get("type") or "function",
                "function": {
                    "name": (call.get("function") or {}).get("name") or "",
                    "arguments": canonical_tool_arguments((call.get("function") or {}).get("arguments") or ""),
                },
            }
            for call in message["tool_calls"]
        ]
    return json.dumps(clean, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _ebnf_exact(value: str) -> str:
    value = value.replace("\\", "\\\\")
    value = value.replace('"', '\\"')
    value = value.replace("\n", "\\n")
    value = value.replace("\r", "\\r")
    value = value.replace("\t", "\\t")
    return f'root ::= "{value}"'


@dataclass(frozen=True)
class ReplayTarget:
    raw_content: str
    assistant: dict[str, Any]
    role: str | None = None


def _record_role(record: dict[str, Any]) -> str | None:
    if record.get("opencode_agent"):
        return str(record["opencode_agent"])
    messages = (record.get("request") or {}).get("messages") or []
    system = "\n".join(str(item.get("content") or "") for item in messages if item.get("role") == "system")
    markers = (
        ("You are a title generator", "title"),
        ("You are the lead SWE-bench engineer", "swe-lead"),
        ("Investigate the delegated SWE-bench issue", "investigator"),
        ("Independently inspect the delegated issue", "patch-planner"),
        ("Review the current git diff", "reviewer"),
    )
    return next((role for marker, role in markers if marker in system), None)


class ReplayController:
    def __init__(
        self,
        trace_path: str | Path | None,
        stop_on_mismatch: bool = True,
        successful_record_start: int = 0,
        maximum_successful_records: int | None = None,
    ):
        if (
            not isinstance(successful_record_start, int)
            or isinstance(successful_record_start, bool)
            or successful_record_start < 0
        ):
            raise ValueError("successful_record_start must be nonnegative")
        if (
            maximum_successful_records is not None
            and (
                isinstance(maximum_successful_records, bool)
                or maximum_successful_records <= 0
            )
        ):
            raise ValueError("maximum_successful_records must be positive")
        self.stop_on_mismatch = stop_on_mismatch
        self.targets: list[ReplayTarget] = []
        self.index = 0
        self.role_targets: dict[str, list[ReplayTarget]] = {}
        self.role_indices: dict[str, int] = {}
        self.skip_unlabeled_requests = False
        self._lock = threading.RLock()
        if trace_path:
            payload = json.loads(Path(trace_path).read_text())
            records = payload.get("requests", payload) if isinstance(payload, dict) else payload
            if not isinstance(records, list):
                raise ValueError("replay trace must be a list or an object containing 'requests'")
            successful_records: list[dict[str, Any]] = []
            for record in records:
                if not isinstance(record, dict):
                    raise TypeError("each replay record must be an object")
                # Recording keeps transient upstream failures for performance
                # accounting, but they have no model output to constrain.
                if record.get("error"):
                    continue
                successful_records.append(record)
            if records and not successful_records:
                raise ValueError("replay trace contains no successful assistant outputs")
            stop = (
                None
                if maximum_successful_records is None
                else successful_record_start + maximum_successful_records
            )
            successful_records = successful_records[
                successful_record_start:stop
            ]
            records = successful_records
            roles = [_record_role(record) for record in records]
            self.skip_unlabeled_requests = any(role and role != "title" for role in roles)
            for record in records:
                role = _record_role(record)
                if role == "title":
                    continue
                assistant = record.get("assistant") or record.get("response", {}).get("assistant")
                raw = record.get("raw_content")
                if assistant is None and raw:
                    assistant = json.loads(raw)
                if not isinstance(assistant, dict):
                    raise TypeError("each replay record needs assistant or raw_content")
                target = ReplayTarget(raw or canonical_message(assistant), assistant, role)
                self.targets.append(target)
                if role:
                    self.role_targets.setdefault(role, []).append(target)

    @property
    def enabled(self) -> bool:
        return bool(self.targets)

    def next(self, agent: str | None = None) -> ReplayTarget:
        with self._lock:
            if agent and agent in self.role_targets:
                index = self.role_indices.get(agent, 0)
                targets = self.role_targets[agent]
                if index >= len(targets):
                    raise RuntimeError(f"replay exhausted for {agent!r} after {index} requests")
                return targets[index]
            if self.index >= len(self.targets):
                raise RuntimeError(f"replay exhausted after {self.index} requests")
            target = self.targets[self.index]
            return target

    def commit(self, target: ReplayTarget, agent: str | None = None) -> None:
        with self._lock:
            if agent and agent in self.role_targets:
                index = self.role_indices.get(agent, 0)
                targets = self.role_targets[agent]
                if index < len(targets) and targets[index] is target:
                    self.role_indices[agent] = index + 1
                return
            if self.index < len(self.targets) and self.targets[self.index] is target:
                self.index += 1

    def completion_status(self) -> dict[str, Any]:
        """Report whether every replay target that can be routed has been consumed."""
        with self._lock:
            if self.role_targets:
                per_role = {
                    role: {
                        "consumed": min(self.role_indices.get(role, 0), len(targets)),
                        "total": len(targets),
                        "remaining": max(0, len(targets) - self.role_indices.get(role, 0)),
                    }
                    for role, targets in sorted(self.role_targets.items())
                }
                total = sum(item["total"] for item in per_role.values())
                consumed = sum(item["consumed"] for item in per_role.values())
            else:
                total = len(self.targets)
                consumed = min(self.index, total)
                per_role = {}
            remaining = max(0, total - consumed)
            return {
                "enabled": self.enabled,
                "complete": remaining == 0,
                "consumed": consumed,
                "total": total,
                "remaining": remaining,
                "per_role": per_role,
            }

    def completion_error(self) -> str | None:
        status = self.completion_status()
        if not status["enabled"] or status["complete"]:
            return None
        missing = ", ".join(
            f"{role}={item['remaining']}"
            for role, item in status["per_role"].items()
            if item["remaining"]
        )
        detail = f" ({missing})" if missing else ""
        return (
            f"replay incomplete: consumed {status['consumed']}/{status['total']} targets; "
            f"{status['remaining']} remaining{detail}"
        )

    def should_replay(self, agent: str | None) -> bool:
        if not self.enabled:
            return False
        if self.role_targets:
            return bool(agent and agent in self.role_targets)
        return not (self.skip_unlabeled_requests and agent is None)

    def constrain(self, body: dict[str, Any], target: ReplayTarget, wire_backend: str) -> dict[str, Any]:
        result = copy.deepcopy(body)
        result["stream"] = False
        calls = target.assistant.get("tool_calls") or []
        if calls:
            tools = copy.deepcopy(result.get("tools") or [])
            available = {(tool.get("function") or {}).get("name") for tool in tools}
            parsed_calls: list[tuple[str, Any]] = []
            for call in calls:
                function = call.get("function") or {}
                name = function.get("name")
                arguments = function.get("arguments", "{}")
                if not name:
                    raise ValueError("tool replay requires a function name")
                if isinstance(arguments, str):
                    try:
                        parsed = json.loads(arguments)
                    except ValueError:
                        parsed = arguments
                else:
                    parsed = arguments
                parsed_calls.append((name, parsed))

            result["parallel_tool_calls"] = len(parsed_calls) > 1
            result["temperature"] = 0
            result.pop("stop", None)
            if wire_backend in {"sglang", "ours"}:
                normal_text = combined_text(target.assistant)
                blocks = [
                    "<tool_call>\n"
                    + json.dumps(
                        {"name": name, "arguments": arguments},
                        ensure_ascii=False,
                        separators=(",", ":"),
                    )
                    + "\n</tool_call>"
                    for name, arguments in parsed_calls
                ]
                expected_raw = normal_text + "\n".join(blocks)
                result["ebnf"] = _ebnf_exact(expected_raw)
                result["ignore_eos"] = True
                result["separate_reasoning"] = False
                result["tool_choice"] = "auto"
                result["max_tokens"] = max(int(result.get("max_tokens") or 0), len(expected_raw) + 64)
                result.pop("max_completion_tokens", None)
                return result

            for name, parsed in parsed_calls:
                if not isinstance(parsed, dict):
                    raise TypeError("tool replay requires JSON-object arguments on this backend")
                if name not in available:
                    raise ValueError(f"replay tool {name!r} is not available in this OpenCode step")
            if len(parsed_calls) > 1:
                raise ValueError("parallel tool replay currently requires the SGLang Qwen tool-call format")

            name, parsed = parsed_calls[0]
            for tool in tools:
                fn = tool.get("function", {})
                if fn.get("name") == name:
                    fn["parameters"] = {
                        "type": "object",
                        "properties": {key: {"const": value} for key, value in parsed.items()},
                        "required": list(parsed),
                        "additionalProperties": False,
                    }
            result["tools"] = tools
            result["tool_choice"] = {"type": "function", "function": {"name": name}}
            if wire_backend == "continuum":
                result.setdefault("vllm_xargs", {})["this_func_call"] = name
            return result

        expected = combined_text(target.assistant)
        grammar = _ebnf_exact(expected)
        result["temperature"] = 0
        result.pop("stop", None)
        if wire_backend in {"sglang", "ours"}:
            result["ebnf"] = grammar
            result["ignore_eos"] = True
            result["separate_reasoning"] = False
        elif wire_backend == "vllm":
            result["structured_outputs"] = {"grammar": grammar}
        elif wire_backend == "continuum":
            result["guided_grammar"] = grammar
            result.setdefault("guided_decoding_backend", "xgrammar")
        else:
            raise ValueError(
                f"text replay needs a constrained-decoding backend; {wire_backend!r} has no configured wire format"
            )
        result["max_tokens"] = max(int(result.get("max_tokens") or 0), len(expected) + 64)
        result.pop("max_completion_tokens", None)
        return result

    def compare(self, target: ReplayTarget, actual: dict[str, Any]) -> dict[str, Any]:
        expected_raw = canonical_replay_message(target.assistant)
        actual_raw = canonical_replay_message(actual)
        matched = actual_raw == expected_raw
        return {
            "matched": matched,
            "expected_sha256": digest(expected_raw),
            "actual_sha256": digest(actual_raw),
            "expected_prefix": expected_raw[:500],
            "actual_prefix": actual_raw[:500],
        }

    def restore_payload(self, target: ReplayTarget, payload: dict[str, Any]) -> None:
        """Restore the captured response before returning it to OpenCode.

        Besides normalizing transport-only fields after an exact match, this repairs
        tolerated mismatches so the agent and its tools remain on the recorded path.
        """
        choices = payload.get("choices") or []
        choice = choices[0] if choices else {}
        message = choice.get("message") or {}
        if not isinstance(message, dict):
            return
        expected = target.assistant
        message["content"] = expected.get("content")
        if expected.get("reasoning_content") not in (None, ""):
            message["reasoning_content"] = expected["reasoning_content"]
        else:
            message.pop("reasoning_content", None)
        if expected.get("tool_calls"):
            # Tool parsers are free to assign transport ids/indexes, and a mismatching
            # backend may return only a prefix of a parallel call set. Return all
            # captured calls with their original, distinct identity.
            message["tool_calls"] = copy.deepcopy(expected["tool_calls"])
            choice["finish_reason"] = "tool_calls"
        else:
            message.pop("tool_calls", None)
            choice["finish_reason"] = "stop"
