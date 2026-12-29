from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class EventTreatmentError(RuntimeError):
    pass


class EventTreatmentFailed(EventTreatmentError):
    def __init__(self, terminal: Mapping[str, Any]):
        self.terminal = dict(terminal)
        super().__init__(
            f"event treatment failed closed: {self.terminal.get('terminal_status')}"
        )


SUCCESS_TERMINALS = {
    "ACTIVE_TRANSFER_CONVERGED",
    "NO_ACTION_CONFIRMED",
}
FAILURE_TERMINALS = {
    "PRE_ACTUATION_FAILED",
    "ACTIVE_TRANSFER_FAILED",
}
KNOWN_TERMINALS = SUCCESS_TERMINALS | FAILURE_TERMINALS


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
        raise EventTreatmentError(
            "event treatment terminal must be finite canonical JSON"
        ) from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _terminal_path(directory: Path, capture_id: str) -> Path:
    key = hashlib.sha256(capture_id.encode("utf-8")).hexdigest()
    return directory / f"{key}.treatment-terminal.json"


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _publish_once(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    try:
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(_canonical_json(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.link(temporary, path)
        except FileExistsError as exc:
            raise EventTreatmentError(
                f"treatment terminal is immutable and already exists: {path}"
            ) from exc
        _fsync_directory(path.parent)
    finally:
        temporary.unlink(missing_ok=True)


def validate_event_treatment_terminal(
    terminal: Mapping[str, Any],
    *,
    expected_run_id: str,
    expected_capture_id: str,
    expected_event_state_digest: str,
) -> dict[str, Any]:
    value = dict(terminal)
    value.pop("terminal_path", None)
    terminal_digest = value.pop("terminal_digest", None)
    if terminal_digest != _digest(value):
        raise EventTreatmentError("event treatment terminal digest mismatch")
    if value.get("schema_version") != "ame.opencode-event-treatment-terminal.v1":
        raise EventTreatmentError("unexpected event treatment terminal schema")
    if value.get("run_id") != expected_run_id:
        raise EventTreatmentError("event treatment run identity mismatch")
    if value.get("capture_id") != expected_capture_id:
        raise EventTreatmentError("event treatment capture identity mismatch")
    if value.get("event_state_digest") != expected_event_state_digest:
        raise EventTreatmentError("event treatment state digest mismatch")
    status = value.get("terminal_status")
    if status not in KNOWN_TERMINALS:
        raise EventTreatmentError(f"unknown event treatment terminal: {status}")
    action_kind = value.get("action_kind")
    component_terminals = value.get("component_terminals")
    if not isinstance(component_terminals, list):
        raise EventTreatmentError("component_terminals must be a list")
    if status == "NO_ACTION_CONFIRMED":
        if not (
            action_kind == "NO_ACTION"
            and value.get("no_budget_command") is True
            and not component_terminals
        ):
            raise EventTreatmentError("invalid no-action terminal")
    if status == "ACTIVE_TRANSFER_CONVERGED":
        if action_kind != "ACTIVE_TRANSFER" or len(component_terminals) != 2:
            raise EventTreatmentError("invalid active-transfer terminal")
        donor, receiver = component_terminals
        if not (
            donor.get("order") == 1
            and donor.get("role") == "donor"
            and donor.get("strong_terminal") is True
            and donor.get("terminal_status") == "CONVERGED"
            and receiver.get("order") == 2
            and receiver.get("role") == "receiver"
            and receiver.get("strong_terminal") is True
            and receiver.get("terminal_status") == "CONVERGED"
        ):
            raise EventTreatmentError(
                "active treatment is not donor-release-before-receiver-grow"
            )
    return {**value, "terminal_digest": terminal_digest}


def commit_event_treatment_terminal(
    directory: Path,
    terminal: Mapping[str, Any],
) -> dict[str, Any]:
    body = dict(terminal)
    if "terminal_digest" in body:
        raise EventTreatmentError("caller must not supply terminal_digest")
    capture_id = body.get("capture_id")
    if not isinstance(capture_id, str) or not capture_id:
        raise EventTreatmentError("capture_id must be a nonempty string")
    complete = {**body, "terminal_digest": _digest(body)}
    path = _terminal_path(directory.resolve(), capture_id)
    _publish_once(path, complete)
    return {**complete, "terminal_path": str(path)}


@dataclass(frozen=True)
class FileEventTreatmentWaiter:
    run_id: str
    directory: Path
    timeout_s: float
    poll_interval_s: float
    cancel_event: threading.Event | None = None

    def __post_init__(self) -> None:
        if not self.run_id.strip():
            raise EventTreatmentError("run_id must be a nonempty string")
        if self.timeout_s <= 0 or self.poll_interval_s <= 0:
            raise EventTreatmentError("treatment wait timeouts must be positive")

    def wait(
        self, *, capture_id: str, event_state_digest: str
    ) -> dict[str, Any]:
        path = _terminal_path(self.directory.resolve(), capture_id)
        started_ns = time.monotonic_ns()
        deadline = time.monotonic() + self.timeout_s
        while True:
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise EventTreatmentError("event treatment wait cancelled")
            if path.exists():
                try:
                    raw = json.loads(path.read_text(encoding="utf-8"))
                except (OSError, json.JSONDecodeError) as exc:
                    raise EventTreatmentError(
                        "cannot load event treatment terminal"
                    ) from exc
                terminal = validate_event_treatment_terminal(
                    raw,
                    expected_run_id=self.run_id,
                    expected_capture_id=capture_id,
                    expected_event_state_digest=event_state_digest,
                )
                terminal["proxy_wait_elapsed_ns"] = (
                    time.monotonic_ns() - started_ns
                )
                terminal["terminal_path"] = str(path)
                if terminal["terminal_status"] in FAILURE_TERMINALS:
                    raise EventTreatmentFailed(terminal)
                return terminal
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("event treatment terminal deadline expired")
            time.sleep(min(self.poll_interval_s, remaining))
