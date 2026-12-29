"""Versioned, component-owned budget convergence terminals for KVCached.

The legacy 24-byte MemInfo SHM remains the data-plane budget actuator.  This
module adds a separate, opt-in causal envelope around that actuator:

* the controller commits a command only after writing the legacy target;
* the SGLang scheduler observes the command at its existing resize safe point;
* only the component process may publish ``CONVERGED`` or ``FAILED``;
* a timeout is never converted into a terminal.

The protocol deliberately records only the latest serialized command.  A
controller must wait for a terminal before issuing the next generation.  This
is sufficient for the current AME shadow experiments and fails closed if that
single-flight invariant is violated.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from kvcached.cli.utils import (
    MemInfoStruct,
    RwLockedShm,
    get_ipc_name,
    get_ipc_path,
    get_kv_cache_limit,
)
from kvcached.utils import SHM_DIR


COMMAND_SCHEMA = "ame.kvcached-budget-command.v1"
TERMINAL_SCHEMA = "ame.kvcached-budget-terminal.v1"
STATE_SCHEMA = "ame.kvcached-budget-state.v1"
RECLAIM_INTENT_SCHEMA = "ame.kvcached-reclaim-intent.v1"
COMMAND_PHASE = "COMMITTED"
TERMINAL_STATUSES = frozenset({"CONVERGED", "FAILED"})

_JOURNAL_ATTR = "_kvcached_ame_budget_terminal_journal"
_COMMAND_FIELDS = {
    "schema_version",
    "phase",
    "component_instance_id",
    "decision_id",
    "semantic_epoch",
    "budget_generation",
    "requested_total_bytes",
    "command_digest",
}


class AMEBudgetTerminalError(ValueError):
    """Raised when a command or terminal violates the causal protocol."""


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
        raise AMEBudgetTerminalError("payload must be finite canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise AMEBudgetTerminalError(f"{name} must be a nonempty string")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise AMEBudgetTerminalError(f"{name} must be a nonnegative integer")
    return value


def _positive_int(name: str, value: Any) -> int:
    value = _nonnegative_int(name, value)
    if value == 0:
        raise AMEBudgetTerminalError(f"{name} must be positive")
    return value


def _journal_dir() -> Path:
    return Path(os.getenv("KVCACHED_AME_BUDGET_JOURNAL_DIR", SHM_DIR)).resolve()


def _safe_ipc_name(ipc_name: str) -> str:
    value = get_ipc_name(_text("ipc_name", ipc_name))
    if value != ipc_name.lstrip("/") or value in {".", ".."}:
        raise AMEBudgetTerminalError("ipc_name must not contain a path")
    return value


def budget_protocol_paths(ipc_name: str) -> Mapping[str, Path]:
    name = _safe_ipc_name(ipc_name)
    base = _journal_dir()
    return {
        "command": base / f"kvcached_ame_budget_command_{name}.json",
        "terminal": base / f"kvcached_ame_budget_terminal_{name}.json",
        "reclaim_intent": base / f"kvcached_ame_reclaim_intent_{name}.json",
        "lock": base / f"kvcached_ame_budget_lock_{name}",
    }


def _read_json(path: Path) -> Mapping[str, Any] | None:
    try:
        raw = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    except OSError as exc:
        raise AMEBudgetTerminalError(f"cannot read journal {path}") from exc
    try:
        value = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise AMEBudgetTerminalError(f"journal is not valid JSON: {path}") from exc
    if not isinstance(value, Mapping):
        raise AMEBudgetTerminalError("journal payload must be an object")
    return value


def _atomic_write_json(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    payload = _canonical_json(value) + "\n"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
        try:
            os.chmod(path, 0o666)
        except OSError:
            pass
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def commit_reclaim_intent(
    ipc_name: str,
    *,
    component_instance_id: str,
    decision_id: str,
    semantic_epoch: int,
    target_budget_bytes: int | None,
    lease_seconds: float = 45.0,
) -> Mapping[str, Any]:
    """Publish a leased CMM drain hint without changing the memory budget."""

    component = _text("component_instance_id", component_instance_id)
    decision = _text("decision_id", decision_id)
    epoch = _nonnegative_int("semantic_epoch", semantic_epoch)
    active = target_budget_bytes is not None
    if active:
        target = _positive_int("target_budget_bytes", target_budget_bytes)
        if not isinstance(lease_seconds, (int, float)) or lease_seconds <= 0:
            raise AMEBudgetTerminalError("reclaim intent lease must be positive")
        expires_ns = time.monotonic_ns() + int(float(lease_seconds) * 1e9)
    else:
        target = None
        expires_ns = 0
    body = {
        "schema_version": RECLAIM_INTENT_SCHEMA,
        "component_instance_id": component,
        "decision_id": decision,
        "semantic_epoch": epoch,
        "active": active,
        "target_budget_bytes": target,
        "expires_at_monotonic_ns": expires_ns,
        "physical_budget_changed": False,
    }
    record = {**body, "command_digest": _digest(body)}
    paths = budget_protocol_paths(ipc_name)
    lock_fd = os.open(paths["lock"], os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        _atomic_write_json(paths["reclaim_intent"], record)
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)
    return record


def read_reclaim_intent(ipc_name: str) -> Mapping[str, Any] | None:
    raw = _read_json(budget_protocol_paths(ipc_name)["reclaim_intent"])
    if raw is None:
        return None
    body = dict(raw)
    claimed = body.pop("command_digest", None)
    if body.get("schema_version") != RECLAIM_INTENT_SCHEMA or claimed != _digest(body):
        raise AMEBudgetTerminalError("reclaim intent digest mismatch")
    return raw


@dataclass(frozen=True)
class BudgetCommand:
    component_instance_id: str
    decision_id: str
    semantic_epoch: int
    budget_generation: int
    requested_total_bytes: int
    command_digest: str

    @classmethod
    def create(
        cls,
        *,
        component_instance_id: str,
        decision_id: str,
        semantic_epoch: int,
        budget_generation: int,
        requested_total_bytes: int,
    ) -> "BudgetCommand":
        body = {
            "schema_version": COMMAND_SCHEMA,
            "phase": COMMAND_PHASE,
            "component_instance_id": _text(
                "component_instance_id", component_instance_id
            ),
            "decision_id": _text("decision_id", decision_id),
            "semantic_epoch": _nonnegative_int("semantic_epoch", semantic_epoch),
            "budget_generation": _positive_int(
                "budget_generation", budget_generation
            ),
            "requested_total_bytes": _positive_int(
                "requested_total_bytes", requested_total_bytes
            ),
        }
        return cls(
            component_instance_id=body["component_instance_id"],
            decision_id=body["decision_id"],
            semantic_epoch=body["semantic_epoch"],
            budget_generation=body["budget_generation"],
            requested_total_bytes=body["requested_total_bytes"],
            command_digest=_digest(body),
        )

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "BudgetCommand":
        if not isinstance(value, Mapping) or set(value) != _COMMAND_FIELDS:
            raise AMEBudgetTerminalError("budget command fields do not match schema")
        if value["schema_version"] != COMMAND_SCHEMA:
            raise AMEBudgetTerminalError("unexpected budget command schema")
        if value["phase"] != COMMAND_PHASE:
            raise AMEBudgetTerminalError("budget command is not committed")
        command = cls.create(
            component_instance_id=value["component_instance_id"],
            decision_id=value["decision_id"],
            semantic_epoch=value["semantic_epoch"],
            budget_generation=value["budget_generation"],
            requested_total_bytes=value["requested_total_bytes"],
        )
        if command.command_digest != value["command_digest"]:
            raise AMEBudgetTerminalError("budget command digest mismatch")
        return command

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": COMMAND_SCHEMA,
            "phase": COMMAND_PHASE,
            "component_instance_id": self.component_instance_id,
            "decision_id": self.decision_id,
            "semantic_epoch": self.semantic_epoch,
            "budget_generation": self.budget_generation,
            "requested_total_bytes": self.requested_total_bytes,
            "command_digest": self.command_digest,
        }


def commit_budget_command(
    ipc_name: str,
    *,
    component_instance_id: str,
    decision_id: str,
    semantic_epoch: int,
    budget_generation: int,
    requested_total_bytes: int,
) -> BudgetCommand:
    """Write the legacy target, then atomically expose its causal command.

    The lock serializes cooperating AME controllers.  The component may apply
    the legacy target before the command becomes visible, but it cannot publish
    a strong terminal until it observes the committed envelope.
    """

    name = _safe_ipc_name(ipc_name)
    command = BudgetCommand.create(
        component_instance_id=component_instance_id,
        decision_id=decision_id,
        semantic_epoch=semantic_epoch,
        budget_generation=budget_generation,
        requested_total_bytes=requested_total_bytes,
    )
    paths = budget_protocol_paths(name)
    lock_fd = os.open(paths["lock"], os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        previous_raw = _read_json(paths["command"])
        if previous_raw is not None:
            previous = BudgetCommand.from_mapping(previous_raw)
            if command.budget_generation < previous.budget_generation:
                raise AMEBudgetTerminalError("budget generation regressed")
            if command.budget_generation == previous.budget_generation:
                if command.command_digest != previous.command_digest:
                    raise AMEBudgetTerminalError(
                        "one budget generation cannot name two commands"
                    )
                return previous

        if not Path(get_ipc_path(name)).is_file():
            raise AMEBudgetTerminalError(
                f"KVCached MemInfo SHM does not exist for {name}"
            )
        with RwLockedShm(name, MemInfoStruct.SHM_SIZE, RwLockedShm.WLOCK) as mm:
            mem_info = MemInfoStruct.from_buffer(mm)
            mem_info.total_size = command.requested_total_bytes
            mem_info.write_to_buffer(mm)
        _atomic_write_json(paths["command"], command.to_mapping())
        return command
    except FileNotFoundError as exc:
        raise AMEBudgetTerminalError(
            f"KVCached MemInfo SHM does not exist for {name}"
        ) from exc
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


def read_budget_command(ipc_name: str) -> BudgetCommand | None:
    raw = _read_json(budget_protocol_paths(ipc_name)["command"])
    return None if raw is None else BudgetCommand.from_mapping(raw)


def read_budget_terminal(ipc_name: str) -> Mapping[str, Any] | None:
    raw = _read_json(budget_protocol_paths(ipc_name)["terminal"])
    if raw is None:
        return None
    if raw.get("schema_version") != TERMINAL_SCHEMA:
        raise AMEBudgetTerminalError("unexpected budget terminal schema")
    body = dict(raw)
    terminal_digest = body.pop("terminal_digest", None)
    if terminal_digest != _digest(body):
        raise AMEBudgetTerminalError("budget terminal digest mismatch")
    return raw


def cleanup_budget_protocol(ipc_name: str) -> tuple[str, ...]:
    """Remove only the three protocol files for one stopped component instance."""

    removed = []
    for path in budget_protocol_paths(ipc_name).values():
        try:
            path.unlink()
            removed.append(str(path))
        except FileNotFoundError:
            pass
    return tuple(removed)


def _safe_int_call(value: Any, method: str) -> int | None:
    fn = getattr(value, method, None)
    if not callable(fn):
        return None
    try:
        result = fn()
        return None if result is None else int(result)
    except Exception:
        return None


class ComponentBudgetTerminalJournal:
    """Component-local state machine evaluated at scheduler safe points."""

    def __init__(
        self,
        *,
        ipc_name: str,
        component_instance_id: str,
        tp_size: int,
    ) -> None:
        self.ipc_name = _safe_ipc_name(ipc_name)
        self.component_instance_id = _text(
            "component_instance_id", component_instance_id
        )
        self.tp_size = _positive_int("tp_size", tp_size)
        self.component_boot_id = str(uuid.uuid4())
        self._last_command_generation = 0
        self._last_command_digest: str | None = None
        self._last_converged_generation = 0
        self._last_terminal_generation = 0
        self._last_failed_reason: str | None = None
        self._state_sequence = 0
        self._memory_epoch = 0
        self._last_state_digest: str | None = None
        self._last_memory_digest: str | None = None
        self._last_published_digest: str | None = None

    def _snapshot(self, allocator: Any, command: BudgetCommand) -> Mapping[str, Any]:
        layers = _positive_int("num_layers", int(allocator.num_layers))
        buffers = _positive_int("num_kv_buffers", int(allocator.num_kv_buffers))
        per_layer = _positive_int("mem_size", int(allocator.mem_size))
        scale = layers * buffers
        mem_info = get_kv_cache_limit(self.ipc_name)
        if mem_info is None:
            raise AMEBudgetTerminalError("KVCached MemInfo SHM disappeared")
        target_blocks = getattr(allocator, "target_num_blocks", None)
        block_bytes = _positive_int(
            "block_mem_size", int(getattr(allocator, "block_mem_size", 0))
        )
        target_total = (
            None
            if target_blocks is None
            else int(target_blocks) * block_bytes * scale
        )
        state = {
            "schema_version": STATE_SCHEMA,
            "component_instance_id": self.component_instance_id,
            "component_boot_id": self.component_boot_id,
            "command_digest": command.command_digest,
            "desired_total_bytes": int(mem_info.total_size),
            "applied_total_bytes": per_layer * scale,
            "applied_per_layer_buffer_bytes": per_layer,
            "used_bytes": int(mem_info.used_size),
            "prealloc_bytes": int(mem_info.prealloc_size),
            "owned_lower_bound_bytes": max(
                per_layer * scale,
                int(mem_info.used_size) + int(mem_info.prealloc_size),
            ),
            "mapped_resident_bytes": _safe_int_call(
                allocator, "get_mapped_memory_size"
            ),
            "allocated_token_blocks": _safe_int_call(
                allocator, "_get_num_alloced_blocks"
            ),
            "in_shrink": bool(getattr(allocator, "in_shrink", False)),
            "target_total_bytes": target_total,
            "geometry": {
                "num_layers": layers,
                "num_kv_buffers": buffers,
                "token_block_bytes": block_bytes,
                "tensor_page_bytes": _positive_int(
                    "page_size", int(allocator.page_allocator.page_size)
                ),
            },
        }
        state_digest = _digest(state)
        memory_digest = _digest(
            {
                key: state[key]
                for key in (
                    "applied_total_bytes",
                    "used_bytes",
                    "prealloc_bytes",
                    "mapped_resident_bytes",
                    "allocated_token_blocks",
                    "in_shrink",
                    "target_total_bytes",
                )
            }
        )
        if state_digest != self._last_state_digest:
            self._state_sequence += 1
            self._last_state_digest = state_digest
        if memory_digest != self._last_memory_digest:
            self._memory_epoch += 1
            self._last_memory_digest = memory_digest
        return {
            **state,
            "state_sequence": self._state_sequence,
            "memory_epoch": self._memory_epoch,
            "physical_state_digest": state_digest,
        }

    def _classification(
        self, command: BudgetCommand, state: Mapping[str, Any]
    ) -> tuple[str, bool, str]:
        if self.tp_size != 1 and os.getenv(
            "KVCACHED_AME_TP_SYMMETRIC_REPRESENTATIVE", ""
        ).strip().lower() not in {"1", "true", "yes", "on"}:
            return "FAILED", True, "TP_AGGREGATED_TERMINAL_UNIMPLEMENTED"
        if command.component_instance_id != self.component_instance_id:
            return "FAILED", True, "COMPONENT_INSTANCE_MISMATCH"
        scale = (
            state["geometry"]["num_layers"]
            * state["geometry"]["num_kv_buffers"]
        )
        if command.requested_total_bytes % scale:
            return "FAILED", True, "TARGET_NOT_DIVISIBLE_BY_KV_GEOMETRY"
        if state["desired_total_bytes"] != command.requested_total_bytes:
            return "WAITING_FOR_TARGET_BINDING", False, "DESIRED_TARGET_MISMATCH"
        if state["applied_total_bytes"] != command.requested_total_bytes:
            return "APPLYING", False, "LOGICAL_BUDGET_NOT_CONVERGED"
        if state["in_shrink"] or state["target_total_bytes"] is not None:
            return "APPLYING", False, "DEFERRED_SHRINK_ACTIVE"
        if state["used_bytes"] + state["prealloc_bytes"] > command.requested_total_bytes:
            return "APPLYING", False, "PHYSICAL_OWNERSHIP_EXCEEDS_TARGET"
        mapped = state.get("mapped_resident_bytes")
        if mapped is not None and int(mapped) > command.requested_total_bytes:
            # Logical free pages are not transferable GPU capacity.  A donor
            # terminal becomes strong only after mappings above the target
            # have actually left the device; the transaction executor may
            # then safely issue the receiver growth command.
            return "APPLYING", False, "PHYSICAL_MAPPING_EXCEEDS_TARGET"
        return "CONVERGED", True, "COMPONENT_CONFIRMED_BUDGET_CONVERGENCE"

    def observe(self, allocator: Any) -> Mapping[str, Any] | None:
        command = read_budget_command(self.ipc_name)
        if command is None:
            return None
        if command.budget_generation < self._last_command_generation:
            return None
        if command.budget_generation == self._last_command_generation:
            if (
                self._last_command_digest is not None
                and command.command_digest != self._last_command_digest
            ):
                raise AMEBudgetTerminalError("same generation changed in flight")
            if (
                self._last_terminal_generation == command.budget_generation
                and self._last_failed_reason is not None
            ):
                state = self._snapshot(allocator, command)
                return self._publish(
                    command,
                    state,
                    "FAILED",
                    True,
                    self._last_failed_reason,
                )
        else:
            if (
                self._last_command_generation
                and self._last_terminal_generation < self._last_command_generation
            ):
                status, strong, reason = (
                    "FAILED",
                    True,
                    "SINGLE_FLIGHT_COMMAND_SUPERSEDED",
                )
                # The arriving generation is rejected, but that rejection is
                # itself a strong terminal.  Adopt and close it so the same
                # command remains immutably failed and a later generation can
                # recover.  Previously the journal retained the old in-flight
                # generation forever, making every subsequent command fail as
                # another apparent supersede.
                self._last_command_generation = command.budget_generation
                self._last_command_digest = command.command_digest
                self._last_terminal_generation = command.budget_generation
                self._last_failed_reason = reason
                state = self._snapshot(allocator, command)
                return self._publish(command, state, status, strong, reason)
            self._last_command_generation = command.budget_generation
            self._last_command_digest = command.command_digest
            self._last_failed_reason = None

        state = self._snapshot(allocator, command)
        status, strong, reason = self._classification(command, state)
        if status == "CONVERGED":
            self._last_converged_generation = command.budget_generation
            self._last_terminal_generation = command.budget_generation
            self._last_failed_reason = None
        elif status == "FAILED":
            self._last_terminal_generation = command.budget_generation
            self._last_failed_reason = reason
        return self._publish(command, state, status, strong, reason)

    def _publish(
        self,
        command: BudgetCommand,
        state: Mapping[str, Any],
        status: str,
        strong: bool,
        reason: str,
    ) -> Mapping[str, Any]:
        body = {
            "schema_version": TERMINAL_SCHEMA,
            "terminal_status": status,
            "strong_terminal": strong,
            "component_instance_id": self.component_instance_id,
            "component_boot_id": self.component_boot_id,
            "decision_id": command.decision_id,
            "semantic_epoch": command.semantic_epoch,
            "budget_generation": command.budget_generation,
            "applied_budget_generation": self._last_converged_generation,
            "command_digest": command.command_digest,
            "requested_total_bytes": command.requested_total_bytes,
            "state_sequence": state["state_sequence"],
            "memory_epoch": state["memory_epoch"],
            "physical_state_digest": state["physical_state_digest"],
            "physical_state": dict(state),
            "reason": reason,
            "observed_monotonic_ns": time.monotonic_ns(),
        }
        record = {**body, "terminal_digest": _digest(body)}
        stable = dict(body)
        stable.pop("observed_monotonic_ns")
        publish_digest = _digest(stable)
        if publish_digest != self._last_published_digest:
            _atomic_write_json(
                budget_protocol_paths(self.ipc_name)["terminal"], record
            )
            self._last_published_digest = publish_digest
        return record


def observe_component_budget_terminal(
    scheduler: Any, allocator: Any
) -> Mapping[str, Any] | None:
    """Observe/publish a budget state from rank zero of the scheduler process."""

    if allocator is None:
        return None
    tp_size = int(getattr(scheduler, "tp_size", 1) or 1)
    journal = getattr(scheduler, _JOURNAL_ATTR, None)
    if journal is None:
        tracker = getattr(getattr(allocator, "page_allocator", None), "mem_info_tracker", None)
        ipc_name = getattr(tracker, "ipc_name", "")
        component_id = os.getenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "").strip()
        if not ipc_name or not component_id:
            raise AMEBudgetTerminalError(
                "budget terminal requires IPC name and KVCACHED_AME_COMPONENT_INSTANCE_ID"
            )
        journal = ComponentBudgetTerminalJournal(
            ipc_name=ipc_name,
            component_instance_id=component_id,
            tp_size=tp_size,
        )
        setattr(scheduler, _JOURNAL_ATTR, journal)
    return journal.observe(allocator)


def observe_component_reclaim_intent(
    scheduler: Any, allocator: Any
) -> Mapping[str, Any] | None:
    """Apply the latest leased drain hint at the scheduler safe point."""

    if allocator is None:
        return None
    tracker = getattr(getattr(allocator, "page_allocator", None), "mem_info_tracker", None)
    ipc_name = str(getattr(tracker, "ipc_name", "") or "")
    component_id = os.getenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "").strip()
    if not ipc_name or not component_id:
        raise AMEBudgetTerminalError(
            "reclaim intent requires IPC name and component instance id"
        )
    command = read_reclaim_intent(ipc_name)
    tree_cache = getattr(scheduler, "tree_cache", None)
    if tree_cache is None:
        return None
    from kvcached.integration.sglang.session_admission_controller import (
        set_admission_reclaim_intent,
    )

    if command is None:
        set_admission_reclaim_intent(tree_cache, target_budget_bytes=None)
        return None
    if str(command.get("component_instance_id") or "") != component_id:
        raise AMEBudgetTerminalError("reclaim intent component mismatch")
    active = bool(command.get("active", False))
    expires_ns = int(command.get("expires_at_monotonic_ns", 0) or 0)
    if not active or expires_ns <= time.monotonic_ns():
        set_admission_reclaim_intent(tree_cache, target_budget_bytes=None)
        return {**command, "observed_active": False}
    set_admission_reclaim_intent(
        tree_cache,
        target_budget_bytes=int(command.get("target_budget_bytes", 0) or 0),
        expires_at_monotonic_ns=expires_ns,
        decision_id=str(command.get("decision_id") or ""),
    )
    return {**command, "observed_active": True}
