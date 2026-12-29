from __future__ import annotations

import contextlib
import threading
import uuid
from dataclasses import dataclass, field
from typing import Any

import requests

BACKEND_KINDS = ("openai", "sglang", "vllm", "continuum", "thunderagent", "ours")
SESSION_SCOPES = ("task", "application_continuation")


def _extract_id(payload: Any) -> str | None:
    if isinstance(payload, str):
        return payload
    if not isinstance(payload, dict):
        return None
    for key in ("session_id", "sessionId", "id", "program_id", "programId"):
        if payload.get(key):
            return str(payload[key])
    return None


@dataclass
class BackendLifecycle:
    kind: str
    admin_url: str | None = None
    session_id: str | None = None
    program_id: str | None = None
    session_admin_url: str | None = None
    capacity_of_str_len: int = 200_000
    timeout: float = 30
    session_scope: str = "task"
    _opened_here: bool = field(default=False, init=False)
    _last_func_call: dict[str, str] = field(default_factory=dict, init=False)
    _task_id: str | None = field(default=None, init=False)
    _application_sessions: dict[str, str] = field(default_factory=dict, init=False)
    _closed_applications: set[str] = field(default_factory=set, init=False)
    _closing_applications: set[str] = field(default_factory=set, init=False)
    _active_application_requests: dict[str, int] = field(
        default_factory=dict, init=False
    )
    _session_lock: threading.RLock = field(
        default_factory=threading.RLock, init=False, repr=False
    )
    _session_condition: threading.Condition = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._session_condition = threading.Condition(self._session_lock)
        if self.kind not in BACKEND_KINDS:
            raise ValueError(f"unknown backend {self.kind!r}; expected one of {BACKEND_KINDS}")
        if self.session_scope not in SESSION_SCOPES:
            raise ValueError(
                f"unknown session scope {self.session_scope!r}; expected one of {SESSION_SCOPES}"
            )
        if self.session_scope == "application_continuation" and self.kind not in {
            "ours",
            "thunderagent",
        }:
            raise ValueError(
                "application-continuation sessions require the ours or thunderagent backend"
            )
        if self.session_scope == "application_continuation" and self.session_id:
            raise ValueError(
                "a fixed backend session id cannot represent multiple application continuations"
            )
        if (
            self.kind == "thunderagent"
            and self.session_scope == "application_continuation"
            and not self.session_admin_url
        ):
            raise ValueError(
                "ThunderAgent application-continuation sessions require a direct session_admin_url"
            )

    def _session_base_url(self) -> str:
        if self.session_admin_url:
            return self.session_admin_url.rstrip("/")
        if self.kind == "ours" and self.admin_url:
            return self.admin_url.rstrip("/")
        raise ValueError("backend session lifecycle requires a direct session admin URL")

    def _open_remote_session(self, requested: str) -> str:
        response = requests.post(
            self._session_base_url() + "/open_session",
            json={
                "session_id": requested,
                "capacity_of_str_len": self.capacity_of_str_len,
            },
            timeout=self.timeout,
        )
        response.raise_for_status()
        try:
            payload: Any = response.json()
        except ValueError:
            payload = response.text.strip()
        return _extract_id(payload) or requested

    def _close_remote_session(self, session_id: str) -> None:
        requests.post(
            self._session_base_url() + "/close_session",
            json={"session_id": session_id},
            timeout=self.timeout,
        ).raise_for_status()

    def _application_session(self, application_id: str | None) -> str:
        if not application_id or application_id == "unknown":
            raise RuntimeError(
                "application-continuation session scope requires X-Session-Id"
            )
        with self._session_lock:
            if application_id in self._closed_applications:
                raise RuntimeError(
                    f"request arrived after continuation terminal: {application_id}"
                )
            if application_id in self._closing_applications:
                raise RuntimeError(
                    f"request raced with continuation terminal: {application_id}"
                )
            existing = self._application_sessions.get(application_id)
            if existing:
                return existing
            if not self._task_id:
                raise RuntimeError("backend lifecycle was not initialized for a task")
            requested = (
                f"opencode-cont-{self._task_id}-{uuid.uuid4().hex[:10]}"
            )
            backend_id = self._open_remote_session(requested)
            if backend_id in self._application_sessions.values():
                raise RuntimeError(
                    f"backend returned a duplicate continuation session id: {backend_id}"
                )
            self._application_sessions[application_id] = backend_id
            return backend_id

    def open(self, task_id: str) -> None:
        if self.kind in {"ours", "thunderagent"}:
            self._task_id = task_id
        if self.kind == "ours":
            if self.session_scope == "application_continuation":
                # Sessions are opened lazily at the backend request boundary,
                # after OpenCode supplies the application continuation id.
                return
            if self.session_id:
                return
            requested = f"opencode-{task_id}-{uuid.uuid4().hex[:10]}"
            self.session_id = self._open_remote_session(requested)
            self._opened_here = True
        elif self.kind == "thunderagent" and not self.program_id:
            # ThunderAgent accepts a caller-stable program id on inference requests.
            self.program_id = f"opencode-{task_id}-{uuid.uuid4().hex[:10]}"

    def close(self) -> None:
        if self.session_scope == "application_continuation":
            with self._session_lock:
                application_ids = list(self._application_sessions)
            for application_id in application_ids:
                try:
                    self.close_application(application_id)
                except Exception:  # noqa: BLE001 - final cleanup must reach program release
                    # Task-final cleanup is best effort.  Keep a failed binding
                    # locally so diagnostics do not claim a remote close that
                    # never happened.
                    continue
            if self.kind == "ours":
                return
        if not self.admin_url:
            return
        if self.kind == "ours" and self.session_id and self._opened_here:
            with contextlib.suppress(requests.RequestException):
                self._close_remote_session(self.session_id)
            self._opened_here = False
        elif self.kind == "thunderagent" and self.program_id:
            with contextlib.suppress(requests.RequestException):
                requests.post(
                    self.admin_url.rstrip("/") + "/programs/release",
                    json={"program_id": self.program_id},
                    timeout=self.timeout,
                ).raise_for_status()

    def close_application(self, application_id: str) -> str:
        """Close one terminal continuation without touching sibling sessions.

        This is a strict semantic terminal, unlike best-effort task cleanup.
        A later request for the same application continuation fails closed.
        """

        if (
            self.kind not in {"ours", "thunderagent"}
            or self.session_scope != "application_continuation"
        ):
            raise RuntimeError(
                "close_application requires a session-capable application_continuation scope"
            )
        with self._session_lock:
            if application_id in self._closing_applications:
                raise RuntimeError(
                    f"continuation close is already in progress: {application_id}"
                )
            backend_id = self._application_sessions.get(application_id)
            if backend_id is None:
                raise KeyError(f"application continuation has no backend session: {application_id}")
            self._closing_applications.add(application_id)
            # A terminal can be discovered by a sibling proxy thread after a
            # request has acquired this backend session but before that
            # request reaches or returns from SGLang.  Deleting/aborting the
            # session in this interval produces an invalid-session response
            # with incomplete usage metadata.  Block new acquisitions via the
            # closing set, then wait for every already-materialized request to
            # leave before issuing the component-local close.
            self._session_condition.wait_for(
                lambda: self._active_application_requests.get(application_id, 0)
                == 0
            )
        try:
            self._close_remote_session(backend_id)
        except Exception:
            with self._session_lock:
                self._closing_applications.discard(application_id)
            raise
        with self._session_lock:
            self._closing_applications.discard(application_id)
            if self._application_sessions.get(application_id) != backend_id:
                raise RuntimeError(
                    f"continuation session binding drifted during close: {application_id}"
                )
            self._application_sessions.pop(application_id, None)
            self._closed_applications.add(application_id)
        return backend_id

    def begin_request(
        self, body: dict[str, Any], application_id: str | None
    ) -> str | None:
        """Atomically bind and acquire one backend continuation request."""

        if (
            self.kind not in {"ours", "thunderagent"}
            or self.session_scope != "application_continuation"
        ):
            return self.enrich(body, application_id)
        if not application_id or application_id == "unknown":
            raise RuntimeError(
                "application-continuation session scope requires X-Session-Id"
            )
        with self._session_condition:
            backend_id = self.enrich(body, application_id)
            self._active_application_requests[application_id] = (
                self._active_application_requests.get(application_id, 0) + 1
            )
            return backend_id

    def finish_request(self, application_id: str | None) -> None:
        """Release one request acquired by :meth:`begin_request`."""

        if (
            self.kind not in {"ours", "thunderagent"}
            or self.session_scope != "application_continuation"
        ):
            return
        if not application_id or application_id == "unknown":
            raise RuntimeError("cannot finish an unidentified continuation request")
        with self._session_condition:
            active = self._active_application_requests.get(application_id, 0)
            if active <= 0:
                raise RuntimeError(
                    f"continuation request release without acquisition: {application_id}"
                )
            if active == 1:
                self._active_application_requests.pop(application_id, None)
            else:
                self._active_application_requests[application_id] = active - 1
            self._session_condition.notify_all()

    def session_bindings(self) -> dict[str, str]:
        with self._session_lock:
            return dict(self._application_sessions)

    def enrich(self, body: dict[str, Any], opencode_session_id: str | None) -> str | None:
        if self.kind == "ours":
            if self.session_scope == "application_continuation":
                backend_id = self._application_session(opencode_session_id)
            else:
                if not self.session_id:
                    raise RuntimeError("ours backend session was not opened")
                backend_id = self.session_id
            body["session_params"] = {"id": backend_id}
            return backend_id
        elif self.kind == "thunderagent":
            if not self.program_id:
                raise RuntimeError("ThunderAgent program was not initialized")
            body["program_id"] = self.program_id
            if self.session_scope == "application_continuation":
                backend_id = self._application_session(opencode_session_id)
                body["session_params"] = {"id": backend_id}
                return backend_id
        elif self.kind == "continuum":
            xargs = dict(body.get("vllm_xargs") or {})
            job_id = self.session_id or opencode_session_id or "opencode"
            xargs["job_id"] = str(job_id)
            if opencode_session_id and opencode_session_id in self._last_func_call:
                xargs["last_func_call"] = self._last_func_call[opencode_session_id]
            body["vllm_xargs"] = xargs
        return None

    def observe_assistant(self, opencode_session_id: str, assistant: dict[str, Any]) -> None:
        if self.kind != "continuum":
            return
        calls = assistant.get("tool_calls") or []
        if not calls:
            return
        name = (calls[-1].get("function") or {}).get("name")
        if name:
            self._last_func_call[opencode_session_id] = str(name)
