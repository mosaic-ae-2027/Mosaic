from __future__ import annotations

import json
import math
import sys
import threading
import time
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Self
from urllib.parse import urlparse

import requests

from ams import AMSProgramHooks

from .admission import FileAdmissionBarrier
from .backend import BackendLifecycle
from .event_capture import FileEventStateCapture
from .replay import ReplayController, ReplayTarget, canonical_message, canonical_tool_arguments
from .semantics import TaskTerminalEvent, extract_completed_task_events


class ReplayMismatchError(RuntimeError):
    def __init__(self, record: dict[str, Any]):
        self.record = record
        replay = record["replay"]
        super().__init__(f"replay mismatch: expected={replay['expected_sha256']} actual={replay['actual_sha256']}")


class RepeatedAssistantResponseError(RuntimeError):
    def __init__(self, session_id: str, repetitions: int):
        self.session_id = session_id
        self.repetitions = repetitions
        super().__init__(
            "probable inference loop: session "
            f"{session_id!r} produced the identical assistant response "
            f"{repetitions} consecutive times"
        )


class _QuietThreadingHTTPServer(ThreadingHTTPServer):
    """Keep expected client disconnects from polluting concurrent-run logs."""

    def handle_error(self, request: Any, client_address: Any) -> None:
        error = sys.exc_info()[1]
        if isinstance(error, (BrokenPipeError, ConnectionResetError)):
            return
        super().handle_error(request, client_address)


def _message_fingerprint(message: dict[str, Any]) -> str:
    import hashlib

    value = json.dumps(message, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(value.encode()).hexdigest()


def _context_snapshot(messages: list[dict[str, Any]], previous: list[str] | None) -> tuple[dict[str, Any], list[str]]:
    fingerprints = [_message_fingerprint(item) for item in messages]
    common = 0
    for left, right in zip(previous or [], fingerprints):
        if left != right:
            break
        common += 1
    if previous is None:
        transition = "first_request"
    elif fingerprints == previous:
        transition = "unchanged"
    elif fingerprints[: len(previous)] == previous:
        transition = "append_only"
    else:
        transition = "rewritten_or_trimmed"
    return (
        {
            "message_count": len(messages),
            "roles": [str(item.get("role", "")) for item in messages],
            "serialized_chars": len(json.dumps(messages, ensure_ascii=False)),
            "message_sha256": fingerprints,
            "transition": transition,
            "common_prefix_messages": common,
            "previous_messages_removed_or_changed": max(0, len(previous or []) - common),
            "current_messages_after_common_prefix": max(0, len(fingerprints) - common),
        },
        fingerprints,
    )


def _parse_qwen_tool_call_content(assistant: dict[str, Any]) -> dict[str, Any]:
    content = assistant.get("content")
    if not isinstance(content, str) or "<tool_call>" not in content or assistant.get("tool_calls"):
        return assistant
    calls: list[dict[str, Any]] = []
    text_parts: list[str] = []
    cursor = 0
    while True:
        start = content.find("<tool_call>", cursor)
        if start < 0:
            text_parts.append(content[cursor:])
            break
        end = content.find("</tool_call>", start)
        if end < 0:
            return assistant
        text_parts.append(content[cursor:start])
        raw_call = content[start + len("<tool_call>") : end].strip()
        try:
            payload = json.loads(raw_call)
        except ValueError:
            return assistant
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            return assistant
        calls.append(
            {
                "type": "function",
                "function": {
                    "name": name,
                    "arguments": canonical_tool_arguments(payload.get("arguments", {})),
                },
            }
        )
        cursor = end + len("</tool_call>")
    if not calls:
        return assistant
    parsed = dict(assistant)
    normal_text = "".join(text_parts).strip()
    if normal_text:
        parsed["content"] = normal_text
    else:
        parsed.pop("content", None)
    parsed["tool_calls"] = calls
    return parsed


def _assistant_from_json(payload: dict[str, Any]) -> dict[str, Any]:
    choices = payload.get("choices") or []
    message = (choices[0].get("message") or {}) if choices else {}
    return _parse_qwen_tool_call_content({
        key: message[key]
        for key in ("content", "reasoning_content", "tool_calls")
        if key in message and message[key] not in (None, "", [])
    })


def _assistant_from_sse(raw: bytes) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    content: list[str] = []
    reasoning: list[str] = []
    tool_calls: dict[int, dict[str, Any]] = {}
    usage: dict[str, Any] = {}
    timing: dict[str, Any] = {}
    text = raw.decode("utf-8", errors="replace")
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if not data or data == "[DONE]":
            continue
        try:
            event = json.loads(data)
        except ValueError:
            continue
        if event.get("usage"):
            usage = event["usage"]
        extension = (event.get("sglext") or {}).get("timing") or event.get("timing")
        if isinstance(extension, dict):
            timing.update(extension)
        choices = event.get("choices") or []
        if not choices:
            continue
        delta = choices[0].get("delta") or {}
        if delta.get("content"):
            content.append(delta["content"])
        if delta.get("reasoning_content"):
            reasoning.append(delta["reasoning_content"])
        for call in delta.get("tool_calls") or []:
            index = int(call.get("index", 0))
            current = tool_calls.setdefault(
                index,
                {
                    "id": call.get("id") or "",
                    "type": call.get("type") or "function",
                    "function": {"name": "", "arguments": ""},
                },
            )
            if call.get("id"):
                current["id"] = call["id"]
            function = call.get("function") or {}
            current["function"]["name"] += function.get("name") or ""
            current["function"]["arguments"] += function.get("arguments") or ""
    assistant: dict[str, Any] = {}
    if content:
        assistant["content"] = "".join(content)
    if reasoning:
        assistant["reasoning_content"] = "".join(reasoning)
    if tool_calls:
        assistant["tool_calls"] = [tool_calls[index] for index in sorted(tool_calls)]
    return _parse_qwen_tool_call_content(assistant), usage, timing


def _sse_for_response(payload: dict[str, Any]) -> bytes:
    response_id = payload.get("id") or f"chatcmpl-{uuid.uuid4().hex}"
    model = payload.get("model") or "replay"
    assistant = _assistant_from_json(payload)
    common = {
        "id": response_id,
        "object": "chat.completion.chunk",
        "created": payload.get("created") or int(time.time()),
        "model": model,
    }
    first = {
        **common,
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}],
        "usage": None,
    }
    content = {
        **common,
        "choices": [{"index": 0, "delta": assistant, "finish_reason": None}],
        "usage": None,
    }
    finish = {
        **common,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": (payload.get("choices") or [{}])[0].get("finish_reason") or "stop",
            }
        ],
        "usage": None,
    }
    usage = {**common, "choices": [], "usage": payload.get("usage")}
    return (
        f"data: {json.dumps(first, ensure_ascii=False)}\n\n"
        f"data: {json.dumps(content, ensure_ascii=False)}\n\n"
        f"data: {json.dumps(finish, ensure_ascii=False)}\n\n"
        f"data: {json.dumps(usage, ensure_ascii=False)}\n\n"
        "data: [DONE]\n\n"
    ).encode()


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = max(0, math.ceil(percentile * len(ordered)) - 1)
    return ordered[index]


def _arbitration_from_headers(headers: Any) -> dict[str, Any] | None:
    """Extract the slack-aware arbiter's per-request decision from ``x-arbiter-*``
    response headers set by kvcached's ``kvarbiter`` proxy (Prism §6.2). Returns
    ``None`` when the upstream is not an arbiter (no such headers), so the field
    is only populated when arbitration is actually in the request path.
    """
    prefix = "x-arbiter-"
    fields = {
        key.lower()[len(prefix):].replace("-", "_"): value
        for key, value in headers.items()
        if key.lower().startswith(prefix)
    }
    return fields or None


@dataclass
class TraceRecorder:
    output_path: Path
    task_id: str
    started_at: float = field(default_factory=time.time)
    requests: list[dict[str, Any]] = field(default_factory=list)
    _contexts: dict[str, list[str]] = field(default_factory=dict)
    _lock: threading.Lock = field(default_factory=threading.Lock)

    def context(self, session_id: str, messages: list[dict[str, Any]]) -> dict[str, Any]:
        with self._lock:
            snapshot, fingerprints = _context_snapshot(messages, self._contexts.get(session_id))
            self._contexts[session_id] = fingerprints
            return snapshot

    def add(self, record: dict[str, Any]) -> None:
        with self._lock:
            record["sequence"] = len(self.requests)
            self.requests.append(record)
            self._write()

    def request_count(self) -> int:
        with self._lock:
            return len(self.requests)

    def _summary(self) -> dict[str, Any]:
        successful = [item for item in self.requests if not item.get("error")]
        latencies = [float(item["timing"]["latency_seconds"]) for item in successful]
        usage = [item.get("usage") or {} for item in successful]
        prompt = sum(int(item.get("prompt_tokens") or 0) for item in usage)
        completion = sum(int(item.get("completion_tokens") or 0) for item in usage)
        cached = sum(
            int((item.get("prompt_tokens_details") or {}).get("cached_tokens") or item.get("cached_tokens") or 0)
            for item in usage
        )
        per_model: dict[str, dict[str, int | float]] = {}
        per_agent: dict[str, dict[str, int | float]] = {}
        per_session: dict[str, dict[str, Any]] = {}
        for item in successful:
            model = item.get("model") or "unknown"
            bucket = per_model.setdefault(
                model,
                {
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_prompt_tokens": 0,
                },
            )
            bucket["requests"] += 1
            bucket["prompt_tokens"] += int((item.get("usage") or {}).get("prompt_tokens") or 0)
            bucket["completion_tokens"] += int((item.get("usage") or {}).get("completion_tokens") or 0)
            bucket["cached_prompt_tokens"] += int(
                ((item.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
                or (item.get("usage") or {}).get("cached_tokens")
                or 0
            )
            agent = item.get("opencode_agent") or "unknown"
            agent_bucket = per_agent.setdefault(
                agent,
                {
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_prompt_tokens": 0,
                },
            )
            agent_bucket["requests"] += 1
            agent_bucket["prompt_tokens"] += int((item.get("usage") or {}).get("prompt_tokens") or 0)
            agent_bucket["completion_tokens"] += int((item.get("usage") or {}).get("completion_tokens") or 0)
            agent_bucket["cached_prompt_tokens"] += int(
                ((item.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
                or (item.get("usage") or {}).get("cached_tokens")
                or 0
            )
            session = item.get("opencode_session_id") or "unknown"
            session_bucket = per_session.setdefault(
                session,
                {
                    "requests": 0,
                    "parent_session_id": item.get("parent_session_id"),
                    "models": [],
                    "agents": [],
                    "context_transitions": [],
                },
            )
            session_bucket["requests"] += 1
            if model not in session_bucket["models"]:
                session_bucket["models"].append(model)
            if agent not in session_bucket["agents"]:
                session_bucket["agents"].append(agent)
            session_bucket["context_transitions"].append(item.get("context", {}).get("transition"))
        for grouped in (per_model, per_agent):
            for bucket in grouped.values():
                bucket["cache_hit_rate"] = (
                    bucket["cached_prompt_tokens"] / bucket["prompt_tokens"]
                    if bucket["prompt_tokens"]
                    else 0
                )
        return {
            "wall_seconds": time.time() - self.started_at,
            "request_count": len(self.requests),
            "successful_request_count": len(successful),
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_prompt_tokens": cached,
            "cache_hit_rate": cached / prompt if prompt else 0,
            "completion_tokens_per_inference_second": completion / sum(latencies) if sum(latencies) else 0,
            "requests_per_wall_second": len(successful) / (time.time() - self.started_at)
            if time.time() > self.started_at
            else 0,
            "latency_seconds": {
                "mean": sum(latencies) / len(latencies) if latencies else None,
                "p90": _percentile(latencies, 0.90),
                "p95": _percentile(latencies, 0.95),
                "p99": _percentile(latencies, 0.99),
            },
            "per_model": per_model,
            "per_agent": per_agent,
            "per_opencode_session": per_session,
            "semantics": {
                "terminal_event_count": sum(
                    len(item.get("semantic_terminal_events") or [])
                    for item in self.requests
                ),
                "scope_release_count": sum(
                    event.get("scope_release") == "CMM_SESSION_CLOSED"
                    for item in self.requests
                    for event in (item.get("semantic_terminal_events") or [])
                ),
                "component_retirement_authorized_count": sum(
                    bool(event.get("component_retirement_authorized"))
                    for item in self.requests
                    for event in (item.get("semantic_terminal_events") or [])
                ),
            },
        }

    def _write(self) -> None:
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema_version": 1,
            "task_id": self.task_id,
            "started_at": self.started_at,
            "requests": self.requests,
            "summary": self._summary(),
        }
        temporary = self.output_path.with_suffix(self.output_path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
        temporary.replace(self.output_path)

    def finish(self) -> dict[str, Any]:
        with self._lock:
            self._write()
            return self._summary()


@dataclass
class ProxyRoute:
    name: str
    upstream_base_url: str
    backend: BackendLifecycle
    replay_wire_backend: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    component_id: str | None = None


@dataclass
class ProxySettings:
    upstream_base_url: str
    api_key: str
    backend: BackendLifecycle
    recorder: TraceRecorder
    replay: ReplayController
    replay_wire_backend: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)
    timeout: float = 900
    routes_by_role: dict[str, ProxyRoute] = field(default_factory=dict)
    routes_by_model: dict[str, ProxyRoute] = field(default_factory=dict)
    fatal_replay_event: threading.Event = field(default_factory=threading.Event)
    fatal_replay_errors: list[str] = field(default_factory=list)
    identical_response_limit: int = 5
    semantic_root_id: str | None = None
    ams_hooks: AMSProgramHooks | None = None
    admission_barrier: FileAdmissionBarrier | None = None
    event_state_capture: FileEventStateCapture | None = None
    _semantic_seen: set[tuple[str, str]] = field(default_factory=set, init=False)
    _semantic_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _response_runs: dict[str, tuple[str, int]] = field(
        default_factory=dict, init=False, repr=False
    )
    _response_run_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    def route(self, agent: str | None, model: str | None) -> ProxyRoute:
        if agent and agent in self.routes_by_role:
            return self.routes_by_role[agent]
        if model and model in self.routes_by_model:
            return self.routes_by_model[model]
        return ProxyRoute(
            "default",
            self.upstream_base_url,
            self.backend,
            self.replay_wire_backend,
            component_id="default",
        )

    def _routes(self) -> list[ProxyRoute]:
        routes = [
            ProxyRoute(
                "default",
                self.upstream_base_url,
                self.backend,
                self.replay_wire_backend,
                component_id="default",
            ),
            *self.routes_by_role.values(),
            *self.routes_by_model.values(),
        ]
        unique: dict[int, ProxyRoute] = {}
        for route in routes:
            previous = unique.get(id(route.backend))
            if previous and (previous.component_id or previous.name) != (
                route.component_id or route.name
            ):
                raise RuntimeError(
                    "one backend lifecycle cannot represent multiple semantic components"
                )
            unique[id(route.backend)] = route
        return list(unique.values())

    def bind_application(
        self,
        route: ProxyRoute,
        application_id: str,
        backend_session_id: str | None,
        request_ordinal: int | None,
    ) -> Mapping[str, Any] | None:
        if self.ams_hooks is None or not backend_session_id or request_ordinal is None:
            return None
        return self.ams_hooks.scope_bound(
            root_id=self.semantic_root_id or self.recorder.task_id,
            continuation_id=application_id,
            component_id=route.component_id or route.name,
            scope_id=backend_session_id,
            call_ordinal=request_ordinal,
        )

    def resource_scope_bindings(self) -> dict[str, list[dict[str, Any]]]:
        """Return a deterministic cross-CMM continuation/session join."""

        if self.ams_hooks is not None:
            rows: dict[str, list[dict[str, Any]]] = {}
            for lease in self.ams_hooks.snapshot()["active_lease_table"]:
                component_id = str(lease["component_id"])
                rows.setdefault(component_id, []).append(
                    {
                        "root_id": str(lease["root_id"]),
                        "application_continuation_id": str(
                            lease["application_id"]
                        ),
                        "backend_session_id": lease["backend_session_id"],
                        "application_role": lease["application_role"],
                        "parent_application_continuation_id": lease[
                            "parent_application_id"
                        ],
                        "materialized_request_count": lease[
                            "materialized_request_count"
                        ],
                        "last_completed_context_tokens": lease[
                            "last_completed_context_tokens"
                        ],
                        "next_request_obligation": lease.get(
                            "next_request_obligation", "MAY_RESUME"
                        ),
                    }
                )
            return {
                component_id: sorted(
                    leases,
                    key=lambda item: (
                        item["root_id"],
                        item["application_continuation_id"],
                    ),
                )
                for component_id, leases in sorted(rows.items())
            }

        bindings: dict[str, list[dict[str, Any]]] = {}
        for route in self._routes():
            component_id = route.component_id or route.name
            bindings[component_id] = sorted(
                (
                    {
                        "application_continuation_id": application_id,
                        "backend_session_id": backend_session_id,
                    }
                    for application_id, backend_session_id in (
                        route.backend.session_bindings().items()
                    )
                ),
                key=lambda item: (
                    item["application_continuation_id"],
                    item["backend_session_id"],
                ),
            )
        return dict(sorted(bindings.items()))

    def materialize_application_request(
        self,
        route: ProxyRoute,
        application_id: str,
        application_role: str | None,
        parent_application_id: str | None,
    ) -> int | None:
        """Expose one request-prefix step to the semantic state compiler."""

        if self.ams_hooks is None:
            return None
        return self.ams_hooks.call_enter(
            root_id=self.semantic_root_id or self.recorder.task_id,
            continuation_id=application_id,
            component_id=route.component_id or route.name,
            role=application_role,
            parent_continuation_id=parent_application_id,
        )

    def complete_application_request(
        self,
        *,
        application_id: str,
        request_ordinal: int | None,
        usage: Mapping[str, Any] | None = None,
        must_resume_after_tool: bool = False,
    ) -> Mapping[str, Any] | None:
        if self.ams_hooks is None or request_ordinal is None:
            return None
        completed_context_tokens = None
        if isinstance(usage, Mapping) and (
            "prompt_tokens" in usage or "completion_tokens" in usage
        ):
            prompt_tokens = usage.get("prompt_tokens", 0)
            completion_tokens = usage.get("completion_tokens", 0)
            if all(
                isinstance(value, int)
                and not isinstance(value, bool)
                and value >= 0
                for value in (prompt_tokens, completion_tokens)
            ):
                completed_context_tokens = prompt_tokens + completion_tokens
        return self.ams_hooks.call_exit(
            root_id=self.semantic_root_id or self.recorder.task_id,
            continuation_id=application_id,
            call_ordinal=request_ordinal,
            completed_context_tokens=completed_context_tokens,
            must_resume=bool(must_resume_after_tool),
        )

    def _close_terminal(self, event: TaskTerminalEvent) -> dict[str, Any]:
        root_id = self.semantic_root_id or self.recorder.task_id
        observed_at = time.time()
        matching = [
            route
            for route in self._routes()
            if event.application_id in route.backend.session_bindings()
        ]
        if len(matching) > 1:
            raise RuntimeError(
                f"continuation is bound to multiple component CMMs: {event.application_id}"
            )
        if matching:
            close_started = time.perf_counter()
            matching[0].backend.close_application(event.application_id)
            close_seconds = time.perf_counter() - close_started
        else:
            close_seconds = None
        if self.ams_hooks is None:
            raise RuntimeError("semantic coordinator disappeared during terminal close")
        decision = self.ams_hooks.continuation_closed(
            root_id=root_id,
            continuation_id=event.application_id,
        )
        return {
            "observed_by_application_id": event.observed_by_application_id,
            "state": event.state,
            "evidence": event.evidence,
            "message_index": event.message_index,
            "observed_at_unix_seconds": observed_at,
            "cmm_close_seconds": close_seconds,
            **decision.to_dict(),
        }

    def consume_terminal_events(
        self, application_id: str, messages: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if self.ams_hooks is None:
            return []
        records: list[dict[str, Any]] = []
        for event in extract_completed_task_events(messages, application_id):
            key = (event.application_id, event.state)
            with self._semantic_lock:
                if key in self._semantic_seen:
                    continue
                self._semantic_seen.add(key)
            try:
                records.append(self._close_terminal(event))
            except Exception:
                with self._semantic_lock:
                    self._semantic_seen.discard(key)
                raise
        return records

    def mark_fatal_proxy_error(self, error: Exception) -> None:
        self.fatal_replay_errors.append(f"{type(error).__name__}: {error}")
        self.fatal_replay_event.set()

    def mark_fatal_replay_error(self, error: Exception) -> None:
        self.mark_fatal_proxy_error(error)

    def observe_assistant_response(
        self, session_id: str, assistant: dict[str, Any]
    ) -> dict[str, Any] | None:
        """Trip a task-level fuse on an exact consecutive response loop.

        Full OpenAI requests legitimately change as tool results are appended,
        so comparing request bodies does not catch a model that submits the
        same rejected tool call forever. The canonical assistant response is
        the stable signal in that failure mode.
        """

        if self.identical_response_limit <= 0:
            return None
        fingerprint = canonical_message(assistant)
        with self._response_run_lock:
            previous_fingerprint, previous_count = self._response_runs.get(
                session_id, ("", 0)
            )
            count = previous_count + 1 if fingerprint == previous_fingerprint else 1
            self._response_runs[session_id] = (fingerprint, count)
        if count < self.identical_response_limit:
            return None
        error = RepeatedAssistantResponseError(session_id, count)
        self.mark_fatal_proxy_error(error)
        return {
            "kind": "identical_assistant_response",
            "session_id": session_id,
            "consecutive_repetitions": count,
            "limit": self.identical_response_limit,
            "error": str(error),
        }


class RecordingProxy:
    def __init__(self, settings: ProxySettings, host: str = "0.0.0.0", port: int = 0):
        self.settings = settings
        handler = self._handler_class(settings)
        self.server = _QuietThreadingHTTPServer((host, port), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)

    @property
    def port(self) -> int:
        return int(self.server.server_address[1])

    def __enter__(self) -> Self:
        self.thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)

    @staticmethod
    def _handler_class(settings: ProxySettings) -> type[BaseHTTPRequestHandler]:
        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *_: Any) -> None:
                return

            def _json_error(self, status: int, message: str) -> None:
                payload = json.dumps({"error": {"message": message, "type": "proxy_error"}}).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def do_GET(self) -> None:
                if self.path.rstrip("/") in {"", "/health"}:
                    payload = b'{"status":"ok"}'
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self._json_error(HTTPStatus.NOT_FOUND, "not found")

            def do_POST(self) -> None:
                if not self.path.endswith("/chat/completions"):
                    self._json_error(HTTPStatus.NOT_FOUND, "only /v1/chat/completions is supported")
                    return
                length = int(self.headers.get("Content-Length", "0"))
                try:
                    body = json.loads(self.rfile.read(length))
                except (ValueError, UnicodeDecodeError) as exc:
                    self._json_error(HTTPStatus.BAD_REQUEST, f"invalid JSON: {exc}")
                    return
                original_stream = bool(body.get("stream"))
                session_id = self.headers.get("X-Session-Id") or self.headers.get("x-session-affinity") or "unknown"
                parent_id = self.headers.get("x-parent-session-id")
                agent = body.pop("opencode_role", None)
                route = settings.route(agent, body.get("model"))
                messages = body.get("messages") if isinstance(body.get("messages"), list) else []
                context = settings.recorder.context(session_id, messages)
                replay_target: ReplayTarget | None = None
                semantic_terminal_events: list[dict[str, Any]] = []
                admission_barrier: dict[str, Any] | None = None
                event_state_capture: dict[str, Any] | None = None
                semantic_request_ordinal: int | None = None
                online_semantic_materialization: dict[str, Any] | None = None
                online_semantic_completion: dict[str, Any] | None = None
                backend_request_acquired = False
                try:
                    # A completed child appears in the parent's tool-result
                    # context. Retire that scope before dispatching the parent
                    # request, which is the first safe reallocation boundary.
                    semantic_terminal_events = settings.consume_terminal_events(
                        session_id, messages
                    )
                    if settings.admission_barrier is not None:
                        admission_barrier = settings.admission_barrier.wait_if_target(
                            completed_request_count=settings.recorder.request_count(),
                            agent=agent,
                            application_id=session_id,
                            parent_application_id=parent_id,
                            request_shape={
                                "model": body.get("model"),
                                "requested_generation_bound_tokens": body.get(
                                    "max_tokens"
                                ),
                                "message_count": context.get("message_count"),
                                "serialized_chars": context.get("serialized_chars"),
                            },
                        )
                    body.update(settings.extra_body)
                    body.update(route.extra_body)
                    # Reserve before the remote open. A concurrent terminal on
                    # another root must see this in-flight demand and keep the
                    # component protected.
                    semantic_request_ordinal = settings.materialize_application_request(
                        route,
                        session_id,
                        agent,
                        parent_id,
                    )
                    backend_session_id = route.backend.begin_request(body, session_id)
                    backend_request_acquired = bool(
                        route.backend.kind in {"ours", "thunderagent"}
                        and route.backend.session_scope
                        == "application_continuation"
                    )
                    online_semantic_materialization = settings.bind_application(
                        route,
                        session_id,
                        backend_session_id,
                        semantic_request_ordinal,
                    )
                    if settings.event_state_capture is not None:
                        event_state_capture = (
                            settings.event_state_capture.capture_if_target(
                                completed_request_count=settings.recorder.request_count(),
                                agent=agent,
                                application_id=session_id,
                                parent_application_id=parent_id,
                                target_component_id=route.component_id or route.name,
                                resource_scope_bindings=(
                                    settings.resource_scope_bindings()
                                ),
                                request_shape={
                                    "model": body.get("model"),
                                    "requested_generation_bound_tokens": body.get(
                                        "max_tokens"
                                    ),
                                    "message_count": context.get("message_count"),
                                    "serialized_chars": context.get(
                                        "serialized_chars"
                                    ),
                                },
                            )
                        )
                    if settings.replay.should_replay(agent):
                        replay_target = settings.replay.next(agent)
                        body = settings.replay.constrain(
                            body,
                            replay_target,
                            route.replay_wire_backend or route.backend.kind,
                        )
                    record = self._forward(
                        body,
                        original_stream,
                        session_id,
                        parent_id,
                        agent,
                        context,
                        replay_target,
                        route,
                        backend_session_id,
                        semantic_terminal_events,
                        admission_barrier,
                        event_state_capture,
                    )
                    assistant = record.get("assistant") or {}
                    tool_calls = (
                        assistant.get("tool_calls")
                        if isinstance(assistant, Mapping)
                        else None
                    )
                    loop_guard = settings.observe_assistant_response(
                        session_id, assistant
                    )
                    online_semantic_completion = (
                        settings.complete_application_request(
                            application_id=session_id,
                            request_ordinal=semantic_request_ordinal,
                            usage=record.get("usage"),
                            must_resume_after_tool=bool(tool_calls)
                            and loop_guard is None,
                        )
                    )
                    semantic_request_ordinal = None
                    record["online_semantic_materialization"] = (
                        online_semantic_materialization
                    )
                    record["online_semantic_completion"] = online_semantic_completion
                    if loop_guard is not None:
                        record["loop_guard"] = loop_guard
                        record["error"] = loop_guard["error"]
                # This handler is a process boundary: upstream, replay, and serialization
                # failures must all become recorded OpenAI-style error responses.
                except Exception as exc:  # noqa: BLE001
                    completion_error = None
                    if semantic_request_ordinal is not None:
                        try:
                            online_semantic_completion = (
                                settings.complete_application_request(
                                    application_id=session_id,
                                    request_ordinal=semantic_request_ordinal,
                                )
                            )
                            semantic_request_ordinal = None
                        except Exception as cleanup_exc:  # noqa: BLE001
                            completion_error = (
                                f"{type(cleanup_exc).__name__}: {cleanup_exc}"
                            )
                    if isinstance(exc, ReplayMismatchError):
                        failed_record = exc.record
                        failed_record["error"] = str(exc)
                    else:
                        failed_record = {
                            "opencode_session_id": session_id,
                            "parent_session_id": parent_id,
                            "opencode_agent": agent,
                            "model": body.get("model"),
                            "context": context,
                            "request": body,
                            "semantic_terminal_events": semantic_terminal_events,
                            "admission_barrier": admission_barrier,
                            "arbitration": None,
                            "event_state_capture": event_state_capture,
                            "online_semantic_materialization": (
                                online_semantic_materialization
                            ),
                            "online_semantic_completion": online_semantic_completion,
                            "online_semantic_completion_error": completion_error,
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    if isinstance(exc, ReplayMismatchError) or (
                        replay_target is not None
                        and isinstance(exc, (TypeError, ValueError, RuntimeError))
                    ):
                        settings.mark_fatal_replay_error(exc)
                    settings.recorder.add(failed_record)
                    self._json_error(HTTPStatus.BAD_GATEWAY, str(exc))
                    return
                finally:
                    if backend_request_acquired:
                        route.backend.finish_request(session_id)
                settings.recorder.add(record)

            def _forward(
                self,
                body: dict[str, Any],
                original_stream: bool,
                session_id: str,
                parent_id: str | None,
                agent: str | None,
                context: dict[str, Any],
                target: ReplayTarget | None,
                route: ProxyRoute,
                backend_session_id: str | None,
                semantic_terminal_events: list[dict[str, Any]],
                admission_barrier: dict[str, Any] | None,
                event_state_capture: dict[str, Any] | None,
            ) -> dict[str, Any]:
                incoming = urlparse(self.path).path
                suffix = incoming.split("/v1", 1)[-1] if "/v1" in incoming else incoming
                url = route.upstream_base_url.rstrip("/") + "/" + suffix.lstrip("/")
                headers = {"Authorization": f"Bearer {settings.api_key}", "Content-Type": "application/json"}
                started_at_monotonic_ns = time.monotonic_ns()
                started_at_unix_seconds = time.time()
                started = time.perf_counter()
                upstream = requests.post(
                    url,
                    headers=headers,
                    json=body,
                    stream=bool(body.get("stream")),
                    timeout=settings.timeout,
                )
                upstream.raise_for_status()
                first_byte: float | None = None
                pending_response: tuple[int, str, bytes] | None = None
                payload: dict[str, Any] | None = None
                if body.get("stream"):
                    self.send_response(upstream.status_code)
                    self.send_header("Content-Type", upstream.headers.get("Content-Type", "text/event-stream"))
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "close")
                    self.end_headers()
                    chunks: list[bytes] = []
                    for chunk in upstream.iter_content(chunk_size=256):
                        if not chunk:
                            continue
                        if first_byte is None:
                            first_byte = time.perf_counter()
                        chunks.append(chunk)
                        self.wfile.write(chunk)
                        self.wfile.flush()
                        if b"data: [DONE]" in b"".join(chunks[-2:]):
                            break
                    raw = b"".join(chunks)
                    assistant, usage, timing_extension = _assistant_from_sse(raw)
                    self.wfile.flush()
                    self.close_connection = True
                else:
                    raw = upstream.content
                    first_byte = time.perf_counter()
                    payload = upstream.json()
                    assistant = _assistant_from_json(payload)
                    usage = payload.get("usage") or {}
                    timing_extension = (payload.get("sglext") or {}).get("timing") or payload.get("timing") or {}
                ended = time.perf_counter()
                finished_at_monotonic_ns = time.monotonic_ns()
                finished_at_unix_seconds = time.time()
                replay_result = settings.replay.compare(target, assistant) if target else None
                if replay_result is not None:
                    replay_result["repaired"] = bool(
                        not replay_result["matched"] and not settings.replay.stop_on_mismatch
                    )
                record = {
                    "opencode_session_id": session_id,
                    "parent_session_id": parent_id,
                    "opencode_agent": agent,
                    "model": body.get("model"),
                    "endpoint": route.name,
                    "upstream_base_url": route.upstream_base_url,
                    "backend_kind": route.backend.kind,
                    "backend_session_id": backend_session_id,
                    "program_id": route.backend.program_id,
                    "semantic_terminal_events": semantic_terminal_events,
                    "admission_barrier": admission_barrier,
                    "arbitration": _arbitration_from_headers(upstream.headers),
                    "event_state_capture": event_state_capture,
                    "context": context,
                    "request": body,
                    "assistant": assistant,
                    "raw_content": canonical_message(assistant),
                    "usage": usage,
                    "timing": {
                        "started_at_monotonic_ns": started_at_monotonic_ns,
                        "finished_at_monotonic_ns": finished_at_monotonic_ns,
                        "started_at_unix_seconds": started_at_unix_seconds,
                        "finished_at_unix_seconds": finished_at_unix_seconds,
                        "latency_seconds": ended - started,
                        "time_to_first_byte_seconds": (first_byte - started) if first_byte else None,
                        "server": {},
                    },
                    "replay": replay_result,
                }
                if replay_result and not replay_result["matched"] and settings.replay.stop_on_mismatch:
                    raise ReplayMismatchError(record)
                accepted_target = bool(
                    target
                    and replay_result
                    and (replay_result["matched"] or not settings.replay.stop_on_mismatch)
                )
                if target and accepted_target:
                    # ``--continue-on-replay-mismatch`` must consume the
                    # mismatched target. Leaving the cursor in place forces
                    # the same constrained response into every later request
                    # and turns one compatibility mismatch into an infinite
                    # agent/tool loop.
                    settings.replay.commit(target, agent)
                route.backend.observe_assistant(
                    session_id,
                    target.assistant if target and accepted_target else assistant,
                )
                if payload is not None:
                    if target and accepted_target:
                        # A tolerated mismatch is repaired at the proxy boundary:
                        # diagnostics retain the actual backend response above, while
                        # OpenCode receives the captured response and therefore executes
                        # the recorded tool calls instead of diverging from the trace.
                        settings.replay.restore_payload(target, payload)
                        raw = json.dumps(payload, ensure_ascii=False).encode()
                    if original_stream:
                        response = _sse_for_response(payload)
                        pending_response = (HTTPStatus.OK, "text/event-stream; charset=utf-8", response)
                    else:
                        pending_response = (upstream.status_code, "application/json", raw)
                if pending_response:
                    status, content_type, response = pending_response
                    self.send_response(status)
                    self.send_header("Content-Type", content_type)
                    self.send_header("Content-Length", str(len(response)))
                    self.send_header("Connection", "close")
                    self.end_headers()
                    self.wfile.write(response)
                    self.wfile.flush()
                    self.close_connection = True
                record["timing"]["server"] = timing_extension
                return record

        return Handler
