from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping

from .event_ordinal import FileEventOrdinalCoordinator
from .event_treatment import FileEventTreatmentWaiter


class EventStateCaptureError(RuntimeError):
    pass


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EventStateCaptureError("event capture must be finite canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _atomic_write(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(_canonical_json(value) + "\n", encoding="utf-8")
    temporary.replace(path)


def _protocol_client() -> tuple[Any, Any]:
    # The OpenCode runner remains usable without KVCached.  The dependency is
    # required only for this explicitly enabled experiment connector.
    try:
        from kvcached.integration.sglang.ame_cmm_state_stamp import (
            commit_cmm_state_request,
            wait_cmm_state_terminal,
        )
    except ImportError as exc:
        raise EventStateCaptureError(
            "event-state capture requires the KVCached package on PYTHONPATH"
        ) from exc
    return commit_cmm_state_request, wait_cmm_state_terminal


def _nonempty(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EventStateCaptureError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class CMMStateEndpoint:
    name: str
    ipc_name: str
    component_instance_id: str
    candidate_target_budget_bytes: tuple[int, ...] = ()


@dataclass
class FileEventStateCapture:
    """Capture CMM state at one natural request-materialization event.

    This is not an admission barrier: only the request that materialized the
    configured event waits for its own read-only state stamps.  No sibling root
    waits for this root, and no release signal exists in the protocol.
    """

    root_id: str
    sequence: int
    agent: str
    output_dir: Path
    components: tuple[CMMStateEndpoint, ...]
    timeout_s: float
    poll_interval_s: float
    maximum_cross_component_skew_ns: int | None = None
    max_revalidation_rounds: int = 0
    ordinal_coordinator: FileEventOrdinalCoordinator | None = None
    capture_only_trigger: bool = False
    capture_ordinals: frozenset[int] | None = None
    treatment_waiter: FileEventTreatmentWaiter | None = None
    selector_kind: str = "root_global_completed_request"
    continuation_request_ordinal: int | None = None
    require_parent_application: bool = False
    cancel_event: threading.Event | None = field(default=None, repr=False)
    _claimed: bool = field(default=False, init=False, repr=False)
    _target_application_id: str | None = field(default=None, init=False, repr=False)
    _target_continuation_request_count: int = field(
        default=0, init=False, repr=False
    )
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    @classmethod
    def from_environment(
        cls, root_id: str, cancel_event: threading.Event | None
    ) -> "FileEventStateCapture | None":
        raw = os.getenv("OPENCODE_AME_EVENT_STATE_CAPTURE_CONFIG", "").strip()
        if not raw:
            return None
        path = Path(raw).resolve()
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EventStateCaptureError(
                f"cannot load event-state capture config: {path}"
            ) from exc
        schema_version = config.get("schema_version")
        if schema_version not in {
            "ame.opencode-event-state-capture.v1",
            "ame.opencode-event-state-capture.v2",
            "ame.opencode-event-state-capture.v3",
        }:
            raise EventStateCaptureError("unexpected event-state capture schema")
        target = (config.get("targets") or {}).get(root_id)
        if target is None:
            return None
        raw_components = config.get("components")
        if not isinstance(raw_components, Mapping) or not raw_components:
            raise EventStateCaptureError("event-state capture requires components")
        components = tuple(
            CMMStateEndpoint(
                name=_nonempty("component name", str(name)),
                ipc_name=_nonempty("ipc_name", item.get("ipc_name")),
                component_instance_id=_nonempty(
                    "component_instance_id", item.get("component_instance_id")
                ),
                candidate_target_budget_bytes=tuple(
                    sorted(
                        {
                            int(value)
                            for value in (
                                item.get("candidate_target_budget_bytes") or []
                            )
                        }
                    )
                ),
            )
            for name, item in sorted(raw_components.items())
            if isinstance(item, Mapping)
        )
        if len(components) != len(raw_components):
            raise EventStateCaptureError("every component endpoint must be an object")
        if any(
            target <= 0
            for component in components
            for target in component.candidate_target_budget_bytes
        ):
            raise EventStateCaptureError(
                "candidate target budgets must be positive integers"
            )
        timeout_s = float(config.get("timeout_s", 1.0))
        poll_interval_s = float(config.get("poll_interval_s", 0.001))
        maximum_skew_ms = config.get("maximum_cross_component_skew_ms")
        maximum_skew_ns = (
            None
            if maximum_skew_ms is None
            else int(float(maximum_skew_ms) * 1e6)
        )
        max_revalidation_rounds = int(config.get("max_revalidation_rounds", 0))
        if timeout_s <= 0 or poll_interval_s <= 0:
            raise EventStateCaptureError("capture timeouts must be positive")
        if maximum_skew_ns is not None and maximum_skew_ns < 0:
            raise EventStateCaptureError("maximum component skew must be nonnegative")
        if max_revalidation_rounds < 0:
            raise EventStateCaptureError("max revalidation rounds must be nonnegative")
        ordinal_coordinator = None
        capture_only_trigger = bool(config.get("capture_only_trigger", False))
        capture_only_selected = bool(
            config.get("capture_only_selected_ordinals", False)
        )
        if capture_only_trigger and capture_only_selected:
            raise EventStateCaptureError(
                "capture filtering must use either trigger-only or selected ordinals"
            )
        capture_filter_enabled = capture_only_trigger or capture_only_selected
        capture_ordinals: frozenset[int] | None = None
        raw_ordinal = config.get("global_ordinal")
        if raw_ordinal is not None:
            if not isinstance(raw_ordinal, Mapping):
                raise EventStateCaptureError("global_ordinal must be an object")
            ordinal_coordinator = FileEventOrdinalCoordinator(
                run_id=_nonempty("ordinal run_id", raw_ordinal.get("run_id")),
                directory=Path(str(raw_ordinal["directory"])).resolve(),
                trigger_ordinal=int(raw_ordinal["trigger_ordinal"]),
                expected_event_count=int(raw_ordinal["expected_event_count"]),
            )
            raw_capture_ordinals = raw_ordinal.get("capture_ordinals")
            if raw_capture_ordinals is not None:
                if not isinstance(raw_capture_ordinals, list):
                    raise EventStateCaptureError("capture_ordinals must be a list")
                try:
                    values = tuple(int(value) for value in raw_capture_ordinals)
                except (TypeError, ValueError) as exc:
                    raise EventStateCaptureError(
                        "capture ordinals must be integers"
                    ) from exc
                if not values or len(set(values)) != len(values):
                    raise EventStateCaptureError(
                        "capture ordinals must be nonempty and unique"
                    )
                if any(
                    value <= 0 or value > ordinal_coordinator.expected_event_count
                    for value in values
                ):
                    raise EventStateCaptureError(
                        "capture ordinal is outside the target population"
                    )
                if ordinal_coordinator.trigger_ordinal not in values:
                    raise EventStateCaptureError(
                        "capture ordinals must contain the primary trigger ordinal"
                    )
                capture_ordinals = frozenset(values)
        if schema_version in {
            "ame.opencode-event-state-capture.v2",
            "ame.opencode-event-state-capture.v3",
        } and (
            ordinal_coordinator is None
        ):
            raise EventStateCaptureError(
                "v2/v3 event capture requires global_ordinal"
            )
        if schema_version == "ame.opencode-event-state-capture.v3":
            if capture_ordinals is None or not capture_only_selected:
                raise EventStateCaptureError(
                    "v3 event capture requires selected capture ordinals"
                )
        elif capture_ordinals is not None or capture_only_selected:
            raise EventStateCaptureError(
                "selected capture ordinals require event capture v3"
            )
        if capture_filter_enabled and ordinal_coordinator is None:
            raise EventStateCaptureError(
                "capture filtering requires a global ordinal coordinator"
            )
        treatment_waiter = None
        raw_treatment = config.get("treatment_terminal")
        if raw_treatment is not None:
            if not isinstance(raw_treatment, Mapping):
                raise EventStateCaptureError("treatment_terminal must be an object")
            if ordinal_coordinator is None or not capture_filter_enabled:
                raise EventStateCaptureError(
                    "treatment_terminal requires trigger-only ordinal capture"
                )
            if capture_ordinals is not None and capture_ordinals != frozenset(
                {ordinal_coordinator.trigger_ordinal}
            ):
                raise EventStateCaptureError(
                    "treatment_terminal cannot target multiple capture ordinals"
                )
            treatment_run_id = _nonempty(
                "treatment run_id", raw_treatment.get("run_id")
            )
            if treatment_run_id != ordinal_coordinator.run_id:
                raise EventStateCaptureError(
                    "ordinal and treatment run identities must match"
                )
            treatment_waiter = FileEventTreatmentWaiter(
                run_id=treatment_run_id,
                directory=Path(str(raw_treatment["directory"])).resolve(),
                timeout_s=float(raw_treatment["timeout_s"]),
                poll_interval_s=float(raw_treatment.get("poll_interval_s", 0.001)),
                cancel_event=cancel_event,
            )
        selector = target.get("selector")
        selector_kind = "root_global_completed_request"
        continuation_request_ordinal = None
        require_parent_application = False
        if selector is not None:
            if schema_version != "ame.opencode-event-state-capture.v2":
                raise EventStateCaptureError(
                    "continuation-local selectors require event capture v2"
                )
            if not isinstance(selector, Mapping):
                raise EventStateCaptureError("event target selector must be an object")
            selector_kind = _nonempty("selector kind", selector.get("kind"))
            if selector_kind != "unique_role_continuation_local_request":
                raise EventStateCaptureError("unexpected event target selector kind")
            continuation_request_ordinal = int(
                selector.get("continuation_request_ordinal", 0)
            )
            require_parent_application = bool(
                selector.get("require_parent_application", False)
            )
            if continuation_request_ordinal <= 0:
                raise EventStateCaptureError(
                    "continuation request ordinal must be positive"
                )
            if not require_parent_application:
                raise EventStateCaptureError(
                    "continuation-local targets must require a parent application"
                )
        return cls(
            root_id=root_id,
            sequence=int(target["sequence"]),
            agent=_nonempty("target agent", target.get("agent")),
            output_dir=Path(str(config["output_dir"])).resolve(),
            components=components,
            timeout_s=timeout_s,
            poll_interval_s=poll_interval_s,
            maximum_cross_component_skew_ns=maximum_skew_ns,
            max_revalidation_rounds=max_revalidation_rounds,
            ordinal_coordinator=ordinal_coordinator,
            capture_only_trigger=capture_filter_enabled,
            capture_ordinals=capture_ordinals,
            treatment_waiter=treatment_waiter,
            selector_kind=selector_kind,
            continuation_request_ordinal=continuation_request_ordinal,
            require_parent_application=require_parent_application,
            cancel_event=cancel_event,
        )

    def _capture_id(self, application_id: str) -> str:
        identity = {
            "root_id": self.root_id,
            "sequence": self.sequence,
            "agent": self.agent,
            "application_continuation_id": application_id,
        }
        return f"opencode-event-{_digest(identity)}"

    def capture_if_target(
        self,
        *,
        completed_request_count: int,
        agent: str | None,
        application_id: str,
        parent_application_id: str | None,
        target_component_id: str,
        resource_scope_bindings: Mapping[str, Any],
        request_shape: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            if self._claimed:
                return None
            observed_continuation_request_ordinal = None
            if self.selector_kind == "root_global_completed_request":
                if completed_request_count != self.sequence or agent != self.agent:
                    return None
            else:
                if agent != self.agent:
                    return None
                if self.require_parent_application and not parent_application_id:
                    return None
                if self._target_application_id is None:
                    self._target_application_id = application_id
                elif self._target_application_id != application_id:
                    raise EventStateCaptureError(
                        "continuation-local target role materialized more than one "
                        "application continuation"
                    )
                self._target_continuation_request_count += 1
                observed_continuation_request_ordinal = (
                    self._target_continuation_request_count
                )
                if (
                    observed_continuation_request_ordinal
                    != self.continuation_request_ordinal
                ):
                    return None
            self._claimed = True

        arrived_unix = time.time()
        arrived_monotonic_ns = time.monotonic_ns()
        capture_id = self._capture_id(application_id)
        ordinal_claim = None
        if self.ordinal_coordinator is not None:
            ordinal_claim = self.ordinal_coordinator.claim(
                {
                    "capture_id": capture_id,
                    "root_id": self.root_id,
                    "sequence": self.sequence,
                    "agent": self.agent,
                    "selector_kind": self.selector_kind,
                    "observed_completed_request_count": completed_request_count,
                    "observed_continuation_request_ordinal": (
                        observed_continuation_request_ordinal
                    ),
                    "application_continuation_id": application_id,
                    "parent_application_continuation_id": parent_application_id,
                    "target_component_id": target_component_id,
                },
                event_arrived_at_unix_seconds=arrived_unix,
                event_arrived_at_monotonic_ns=arrived_monotonic_ns,
            )
        state_capture_selected = (
            not self.capture_only_trigger
            or ordinal_claim is None
            or (
                ordinal_claim.ordinal in self.capture_ordinals
                if self.capture_ordinals is not None
                else ordinal_claim.is_trigger
            )
        )
        file_key = _digest({"capture_id": capture_id})
        materialized_path = self.output_dir / f"{file_key}.materialized.json"
        terminal_path = self.output_dir / f"{file_key}.observed.json"
        failed_path = self.output_dir / f"{file_key}.failed.json"
        materialized = {
            "schema_version": "ame.opencode-semantic-event-materialized.v1",
            "capture_id": capture_id,
            "root_id": self.root_id,
            "sequence": self.sequence,
            "agent": self.agent,
            "target_selector": {
                "kind": self.selector_kind,
                "source_trace_sequence": self.sequence,
                "continuation_request_ordinal": self.continuation_request_ordinal,
                "require_parent_application": self.require_parent_application,
            },
            "observed_completed_request_count": completed_request_count,
            "observed_continuation_request_ordinal": (
                observed_continuation_request_ordinal
            ),
            "application_continuation_id": application_id,
            "parent_application_continuation_id": parent_application_id,
            "target_component_id": target_component_id,
            "resource_scope_bindings": dict(resource_scope_bindings),
            "request_shape": None if request_shape is None else dict(request_shape),
            "arrived_at_unix_seconds": arrived_unix,
            "arrived_at_monotonic_ns": arrived_monotonic_ns,
            "global_event_ordinal_claim": (
                None if ordinal_claim is None else ordinal_claim.to_mapping()
            ),
            "state_capture_selected": state_capture_selected,
            "state_capture_selection": {
                "mode": (
                    "ALL_EVENTS"
                    if not self.capture_only_trigger
                    else (
                        "SELECTED_GLOBAL_ORDINALS"
                        if self.capture_ordinals is not None
                        else "PRIMARY_TRIGGER_ONLY"
                    )
                ),
                "capture_ordinals": (
                    None
                    if self.capture_ordinals is None
                    else sorted(self.capture_ordinals)
                ),
            },
            "global_barrier": False,
            "release_signal": None,
            "actuation": None,
        }
        materialized = {**materialized, "materialized_digest": _digest(materialized)}
        _atomic_write(materialized_path, materialized)

        if not state_capture_selected:
            returned_ns = time.monotonic_ns()
            return {
                "schema_version": "ame.opencode-event-ordinal-ref.v1",
                "capture_id": capture_id,
                "materialized_path": str(materialized_path),
                "materialized_digest": materialized["materialized_digest"],
                "global_event_ordinal_claim": ordinal_claim.to_mapping(),
                "state_capture_performed": False,
                "proxy_capture_delay_ns": returned_ns - arrived_monotonic_ns,
                "global_barrier": False,
                "release_signal": None,
                "actuation": None,
            }

        try:
            commit, wait = _protocol_client()
            requests: list[dict[str, Any]] = []
            for component in self.components:
                request = commit(
                    component.ipc_name,
                    capture_id=capture_id,
                    component_instance_id=component.component_instance_id,
                    **(
                        {
                            "candidate_target_budget_bytes": (
                                component.candidate_target_budget_bytes
                            )
                        }
                        if component.candidate_target_budget_bytes
                        else {}
                    ),
                )
                requests.append(
                    {
                        "round": 0,
                        "component": component.name,
                        "component_capture_id": capture_id,
                        "request_digest": request["request_digest"],
                        "candidate_target_budget_bytes": list(
                            component.candidate_target_budget_bytes
                        ),
                    }
                )
            deadline_ns = arrived_monotonic_ns + int(self.timeout_s * 1e9)
            observations = {}
            for component in self.components:
                if self.cancel_event is not None and self.cancel_event.is_set():
                    raise EventStateCaptureError("event-state capture cancelled")
                remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
                if remaining_s <= 0:
                    raise TimeoutError("event-state capture shared deadline expired")
                observations[component.name] = wait(
                    component.ipc_name,
                    capture_id=capture_id,
                    component_instance_id=component.component_instance_id,
                    timeout_s=remaining_s,
                    poll_interval_s=self.poll_interval_s,
                    **(
                        {
                            "candidate_target_budget_bytes": (
                                component.candidate_target_budget_bytes
                            )
                        }
                        if component.candidate_target_budget_bytes
                        else {}
                    ),
                )
            observation_rounds = []

            def midpoint_by_component() -> dict[str, int]:
                return {
                    name: (
                        int(item["state_stamp"]["capture_started_monotonic_ns"])
                        + int(item["state_stamp"]["capture_finished_monotonic_ns"])
                    )
                    // 2
                    for name, item in observations.items()
                    if item.get("status") == "OBSERVED" and item.get("state_stamp")
                }

            initial_midpoints = midpoint_by_component()
            observation_rounds.append(
                {
                    "round": 0,
                    "revalidated_components": [
                        component.name for component in self.components
                    ],
                    "component_midpoint_monotonic_ns": initial_midpoints,
                    "component_terminal_digests": {
                        name: item["terminal_digest"]
                        for name, item in observations.items()
                    },
                }
            )
            for round_index in range(1, self.max_revalidation_rounds + 1):
                midpoints = midpoint_by_component()
                if len(midpoints) != len(self.components):
                    break
                newest = max(midpoints.values())
                oldest = min(midpoints.values())
                if (
                    self.maximum_cross_component_skew_ns is None
                    or newest - oldest <= self.maximum_cross_component_skew_ns
                ):
                    break
                stale = [
                    component
                    for component in self.components
                    if midpoints[component.name]
                    < newest - self.maximum_cross_component_skew_ns
                ]
                for component in stale:
                    component_capture_id = (
                        f"{capture_id}:revalidation:{round_index}:{component.name}"
                    )
                    request = commit(
                        component.ipc_name,
                        capture_id=component_capture_id,
                        component_instance_id=component.component_instance_id,
                        **(
                            {
                                "candidate_target_budget_bytes": (
                                    component.candidate_target_budget_bytes
                                )
                            }
                            if component.candidate_target_budget_bytes
                            else {}
                        ),
                    )
                    requests.append(
                        {
                            "round": round_index,
                            "component": component.name,
                            "component_capture_id": component_capture_id,
                            "request_digest": request["request_digest"],
                            "candidate_target_budget_bytes": list(
                                component.candidate_target_budget_bytes
                            ),
                        }
                    )
                for component in stale:
                    if self.cancel_event is not None and self.cancel_event.is_set():
                        raise EventStateCaptureError("event-state capture cancelled")
                    remaining_s = (deadline_ns - time.monotonic_ns()) / 1e9
                    if remaining_s <= 0:
                        raise TimeoutError(
                            "event-state capture revalidation deadline expired"
                        )
                    component_capture_id = (
                        f"{capture_id}:revalidation:{round_index}:{component.name}"
                    )
                    observations[component.name] = wait(
                        component.ipc_name,
                        capture_id=component_capture_id,
                        component_instance_id=component.component_instance_id,
                        timeout_s=remaining_s,
                        poll_interval_s=self.poll_interval_s,
                        **(
                            {
                                "candidate_target_budget_bytes": (
                                    component.candidate_target_budget_bytes
                                )
                            }
                            if component.candidate_target_budget_bytes
                            else {}
                        ),
                    )
                observation_rounds.append(
                    {
                        "round": round_index,
                        "revalidated_components": [item.name for item in stale],
                        "component_midpoint_monotonic_ns": midpoint_by_component(),
                        "component_terminal_digests": {
                            name: item["terminal_digest"]
                            for name, item in observations.items()
                        },
                    }
                )
            observed_ns = time.monotonic_ns()
            midpoint_by_component_ns = midpoint_by_component()
            if len(midpoint_by_component_ns) != len(self.components):
                failures = {
                    name: item.get("error")
                    for name, item in observations.items()
                    if item.get("status") != "OBSERVED"
                }
                raise EventStateCaptureError(
                    f"one or more CMM state stamps failed: {failures}"
                )
            midpoint_values = list(midpoint_by_component_ns.values())
            cross_component_skew_ns = max(midpoint_values) - min(midpoint_values)
            skew_converged = (
                self.maximum_cross_component_skew_ns is None
                or cross_component_skew_ns
                <= self.maximum_cross_component_skew_ns
            )
            observed = {
                "schema_version": "ame.opencode-event-cmm-state.v1",
                "capture_id": capture_id,
                "materialized_digest": materialized["materialized_digest"],
                "global_event_ordinal_claim": (
                    None if ordinal_claim is None else ordinal_claim.to_mapping()
                ),
                "state_requests": requests,
                "component_observations": observations,
                "component_midpoint_monotonic_ns": midpoint_by_component_ns,
                "cross_component_snapshot_skew_ns": cross_component_skew_ns,
                "maximum_cross_component_skew_ns": (
                    self.maximum_cross_component_skew_ns
                ),
                "skew_converged": skew_converged,
                "revalidation_round_count": len(observation_rounds) - 1,
                "observation_rounds": observation_rounds,
                "proxy_capture_delay_ns": observed_ns - arrived_monotonic_ns,
                "observed_at_monotonic_ns": observed_ns,
                "global_barrier": False,
                "release_signal": None,
                "actuation": None,
                "side_effects": False,
            }
            observed = {**observed, "event_state_digest": _digest(observed)}
            _atomic_write(terminal_path, observed)
        except Exception as exc:
            failure = {
                "schema_version": "ame.opencode-event-cmm-state-failure.v1",
                "capture_id": capture_id,
                "materialized_digest": materialized["materialized_digest"],
                "failed_at_monotonic_ns": time.monotonic_ns(),
                "error": f"{type(exc).__name__}: {exc}",
                "global_barrier": False,
                "actuation": None,
            }
            _atomic_write(failed_path, {**failure, "failure_digest": _digest(failure)})
            raise

        treatment_terminal = None
        if self.treatment_waiter is not None:
            treatment_failed_path = self.output_dir / f"{file_key}.treatment-failed.json"
            try:
                treatment_terminal = self.treatment_waiter.wait(
                    capture_id=capture_id,
                    event_state_digest=observed["event_state_digest"],
                )
            except Exception as exc:
                treatment_failure = {
                    "schema_version": "ame.opencode-event-treatment-wait-failure.v1",
                    "capture_id": capture_id,
                    "event_state_digest": observed["event_state_digest"],
                    "failed_at_monotonic_ns": time.monotonic_ns(),
                    "error": f"{type(exc).__name__}: {exc}",
                    "global_barrier": False,
                    "release_signal": None,
                }
                _atomic_write(
                    treatment_failed_path,
                    {
                        **treatment_failure,
                        "failure_digest": _digest(treatment_failure),
                    },
                )
                raise

        returned_ns = time.monotonic_ns()

        return {
            "schema_version": "ame.opencode-event-cmm-state-ref.v1",
            "capture_id": capture_id,
            "materialized_path": str(materialized_path),
            "observed_path": str(terminal_path),
            "materialized_digest": materialized["materialized_digest"],
            "event_state_digest": observed["event_state_digest"],
            "global_event_ordinal_claim": (
                None if ordinal_claim is None else ordinal_claim.to_mapping()
            ),
            "state_capture_performed": True,
            "component_terminal_digests": {
                name: item["terminal_digest"] for name, item in observations.items()
            },
            "cross_component_snapshot_skew_ns": observed[
                "cross_component_snapshot_skew_ns"
            ],
            "skew_converged": observed["skew_converged"],
            "revalidation_round_count": observed["revalidation_round_count"],
            "proxy_capture_delay_ns": observed["proxy_capture_delay_ns"],
            "proxy_epoch_hold_delay_ns": returned_ns - arrived_monotonic_ns,
            "global_barrier": False,
            "release_signal": None,
            "treatment_terminal": treatment_terminal,
            "actuation": (
                None
                if treatment_terminal is None
                else {
                    "candidate_id": treatment_terminal.get("candidate_id"),
                    "terminal_status": treatment_terminal["terminal_status"],
                    "terminal_digest": treatment_terminal["terminal_digest"],
                }
            ),
        }
