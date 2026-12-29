from __future__ import annotations

import json
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from .backend import BACKEND_KINDS, SESSION_SCOPES, BackendLifecycle


@dataclass(frozen=True)
class EndpointSpec:
    name: str
    base_url: str
    backend_kind: str = "openai"
    admin_url: str | None = None
    session_admin_url: str | None = None
    session_id: str | None = None
    program_id: str | None = None
    session_scope: str = "task"
    component_id: str | None = None
    wire_backend: str | None = None
    extra_body: dict[str, Any] = field(default_factory=dict)

    def lifecycle(self) -> BackendLifecycle:
        return BackendLifecycle(
            kind=self.backend_kind,
            admin_url=self.admin_url,
            session_admin_url=self.session_admin_url,
            session_id=self.session_id,
            program_id=self.program_id,
            session_scope=self.session_scope,
        )


@dataclass(frozen=True)
class EndpointRouting:
    endpoints: dict[str, EndpointSpec] = field(default_factory=dict)
    roles: dict[str, str] = field(default_factory=dict)
    models: dict[str, str] = field(default_factory=dict)

    def validate_team(self, role_names: set[str], model_names: set[str]) -> None:
        unknown_roles = set(self.roles) - role_names
        if unknown_roles:
            raise ValueError(f"endpoint config contains unknown roles: {sorted(unknown_roles)}")
        unknown_models = set(self.models) - model_names
        if unknown_models:
            raise ValueError(f"endpoint config contains models not used by this team: {sorted(unknown_models)}")

    def without_program_semantics(self) -> "EndpointRouting":
        """Keep routing/wire protocol while removing AMS and backend sessions."""

        return EndpointRouting(
            endpoints={
                name: replace(
                    endpoint,
                    backend_kind="sglang",
                    admin_url=None,
                    session_admin_url=None,
                    session_id=None,
                    program_id=None,
                    session_scope="task",
                    component_id=None,
                )
                for name, endpoint in self.endpoints.items()
            },
            roles=dict(self.roles),
            models=dict(self.models),
        )


def _string_mapping(value: Any, field_name: str, endpoint_names: set[str]) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"endpoint config {field_name!r} must be a JSON object")
    result = {str(key): str(endpoint) for key, endpoint in value.items()}
    missing = set(result.values()) - endpoint_names
    if missing:
        raise ValueError(f"endpoint config {field_name!r} references missing endpoints: {sorted(missing)}")
    return result


def load_endpoint_routing(path: str | Path | None) -> EndpointRouting:
    if not path:
        return EndpointRouting()
    payload = json.loads(Path(path).read_text())
    if not isinstance(payload, dict):
        raise TypeError(f"{path} must contain a JSON object")
    raw_endpoints = payload.get("endpoints")
    if not isinstance(raw_endpoints, dict) or not raw_endpoints:
        raise ValueError("endpoint config must contain a non-empty 'endpoints' object")
    endpoints: dict[str, EndpointSpec] = {}
    for name, raw in raw_endpoints.items():
        if not isinstance(raw, dict):
            raise TypeError(f"endpoint {name!r} must be a JSON object")
        base_url = raw.get("base_url")
        if not isinstance(base_url, str) or not base_url:
            raise ValueError(f"endpoint {name!r} requires base_url")
        backend_kind = str(raw.get("backend", "openai"))
        if backend_kind not in BACKEND_KINDS:
            raise ValueError(f"endpoint {name!r} has unsupported backend {backend_kind!r}")
        session_scope = str(raw.get("session_scope", "task"))
        if session_scope not in SESSION_SCOPES:
            raise ValueError(
                f"endpoint {name!r} has unsupported session_scope {session_scope!r}"
            )
        wire_backend = raw.get("wire_backend")
        if wire_backend is not None and wire_backend not in {"sglang", "vllm", "continuum"}:
            raise ValueError(f"endpoint {name!r} has unsupported wire_backend {wire_backend!r}")
        extra_body = raw.get("extra_body") or {}
        if not isinstance(extra_body, dict):
            raise TypeError(f"endpoint {name!r} extra_body must be a JSON object")
        endpoints[str(name)] = EndpointSpec(
            name=str(name),
            base_url=base_url,
            backend_kind=backend_kind,
            admin_url=raw.get("admin_url"),
            session_admin_url=raw.get("session_admin_url"),
            session_id=raw.get("session_id"),
            program_id=raw.get("program_id"),
            session_scope=session_scope,
            component_id=str(raw.get("component_id") or name),
            wire_backend=wire_backend,
            extra_body=extra_body,
        )
    names = set(endpoints)
    return EndpointRouting(
        endpoints=endpoints,
        roles=_string_mapping(payload.get("roles"), "roles", names),
        models=_string_mapping(payload.get("models"), "models", names),
    )
