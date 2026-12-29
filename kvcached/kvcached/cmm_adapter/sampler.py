"""Scheduler-safe CMM state sampling for a background controller."""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

class OnlineCMMStateSamplerError(RuntimeError):
    pass


@dataclass(frozen=True)
class OnlineCMMEndpoint:
    name: str
    ipc_name: str
    component_instance_id: str
    candidate_target_budget_bytes: tuple[int, ...] = ()


CMMCommit = Callable[..., Mapping[str, Any]]
CMMWait = Callable[..., Mapping[str, Any]]


def _digest(value: Mapping[str, Any]) -> str:
    try:
        payload = json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise OnlineCMMStateSamplerError(
            "CMM state cut must be finite JSON"
        ) from exc
    return hashlib.sha256(payload.encode()).hexdigest()


def _default_protocol() -> tuple[CMMCommit, CMMWait]:
    from kvcached.integration.sglang.ame_cmm_state_stamp import (
        commit_cmm_state_request,
        wait_cmm_state_terminal,
    )

    return commit_cmm_state_request, wait_cmm_state_terminal


def capture_online_cmm_state(
    materialized: Mapping[str, Any],
    endpoints: Sequence[OnlineCMMEndpoint],
    *,
    timeout_s: float,
    poll_interval_s: float = 0.001,
    maximum_cross_component_skew_ms: float = 50.0,
    commit: CMMCommit | None = None,
    wait: CMMWait | None = None,
) -> Mapping[str, Any]:
    """Capture one read-only cross-CMM state cut under a shared deadline."""

    if timeout_s <= 0 or poll_interval_s <= 0:
        raise OnlineCMMStateSamplerError("CMM sampler timeouts must be positive")
    if maximum_cross_component_skew_ms < 0:
        raise OnlineCMMStateSamplerError("CMM skew bound must be nonnegative")
    components = tuple(endpoints)
    if not components or len({item.name for item in components}) != len(components):
        raise OnlineCMMStateSamplerError("CMM endpoints must be nonempty and unique")
    if len({item.component_instance_id for item in components}) != len(components):
        raise OnlineCMMStateSamplerError("CMM component identities must be unique")
    if commit is None or wait is None:
        default_commit, default_wait = _default_protocol()
        commit = default_commit if commit is None else commit
        wait = default_wait if wait is None else wait

    capture_id = str(materialized.get("capture_id") or "")
    materialized_digest = str(materialized.get("materialized_digest") or "")
    if not capture_id or not materialized_digest:
        raise OnlineCMMStateSamplerError("materialized cut identity is incomplete")
    deadline_ns = time.monotonic_ns() + int(timeout_s * 1e9)
    requests = {}
    for endpoint in components:
        request = commit(
            endpoint.ipc_name,
            capture_id=capture_id,
            component_instance_id=endpoint.component_instance_id,
            **(
                {
                    "candidate_target_budget_bytes": (
                        endpoint.candidate_target_budget_bytes
                    )
                }
                if endpoint.candidate_target_budget_bytes
                else {}
            ),
        )
        requests[endpoint.name] = request
    observations = {}
    for endpoint in components:
        remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
        if remaining_s <= 0:
            raise TimeoutError("online CMM shared deadline expired")
        terminal = wait(
            endpoint.ipc_name,
            capture_id=capture_id,
            component_instance_id=endpoint.component_instance_id,
            timeout_s=remaining_s,
            poll_interval_s=poll_interval_s,
            **(
                {
                    "candidate_target_budget_bytes": (
                        endpoint.candidate_target_budget_bytes
                    )
                }
                if endpoint.candidate_target_budget_bytes
                else {}
            ),
        )
        if terminal.get("status") != "OBSERVED" or not isinstance(
            terminal.get("state_stamp"), Mapping
        ):
            raise OnlineCMMStateSamplerError(
                f"CMM state capture failed: {endpoint.name}"
            )
        if (
            terminal["state_stamp"].get("component_instance_id")
            != endpoint.component_instance_id
        ):
            raise OnlineCMMStateSamplerError("CMM state identity mismatch")
        observations[endpoint.name] = terminal

    midpoints = {
        name: (
            int(terminal["state_stamp"]["capture_started_monotonic_ns"])
            + int(terminal["state_stamp"]["capture_finished_monotonic_ns"])
        )
        // 2
        for name, terminal in observations.items()
    }
    skew_ns = max(midpoints.values()) - min(midpoints.values())
    max_skew_ns = int(maximum_cross_component_skew_ms * 1e6)
    finished_ns = time.monotonic_ns()
    body = {
        "schema_version": "ame.opencode-event-cmm-state.v1",
        "capture_id": capture_id,
        "materialized_digest": materialized_digest,
        "state_requests": {
            name: {
                "request_digest": request.get("request_digest"),
                "candidate_target_budget_bytes": list(
                    next(
                        item.candidate_target_budget_bytes
                        for item in components
                        if item.name == name
                    )
                ),
            }
            for name, request in sorted(requests.items())
        },
        "component_observations": observations,
        "component_midpoint_monotonic_ns": midpoints,
        "cross_component_snapshot_skew_ns": skew_ns,
        "maximum_cross_component_skew_ns": max_skew_ns,
        "skew_converged": skew_ns <= max_skew_ns,
        "observed_at_monotonic_ns": finished_ns,
        "global_barrier": False,
        "release_signal": None,
        "actuation": None,
        "side_effects": False,
    }
    return {**body, "event_state_digest": _digest(body)}
