"""Durable authority for reserve-aware global component budgets.

Component journals prove each local budget command.  This journal provides the
missing global commit record: which complete component vector and reserve are
authoritative for the next allocation epoch.  Partial failures never guess a
vector; they transition the pool to ``RECONCILIATION_REQUIRED`` until a fresh
strongly converged cross-component observation is committed.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Tuple

from gmm.online.transaction import BudgetTransaction


POOL_SCHEMA = "ame.runtime-pool-state.v1"
ACTIVE = "ACTIVE"
PREPARED = "PREPARED"
RECONCILIATION_REQUIRED = "RECONCILIATION_REQUIRED"


class RuntimePoolJournalError(RuntimeError):
    pass


def _canonical(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimePoolJournalError("pool state must be finite JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise RuntimePoolJournalError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise RuntimePoolJournalError(f"{name} must be a nonnegative integer")
    return int(value)


def _budgets(value: Mapping[str, int]) -> Tuple[Tuple[str, int], ...]:
    if not isinstance(value, Mapping) or not value:
        raise RuntimePoolJournalError("component budgets must not be empty")
    rows = []
    for component, budget in value.items():
        if not isinstance(component, str) or not component.strip():
            raise RuntimePoolJournalError("component id must be nonempty")
        rows.append((component, _nonnegative_int("component budget", budget)))
    return tuple(sorted(rows))


@dataclass(frozen=True)
class RuntimePoolState:
    pool_id: str
    pool_generation: int
    status: str
    pool_budget_bytes: int
    component_budgets: Tuple[Tuple[str, int], ...] | None
    reserve_bytes: int
    last_stable_component_budgets: Tuple[Tuple[str, int], ...]
    last_transaction_terminal_digest: str | None = None
    reconciliation_evidence_digest: str | None = None
    pending_transaction_digest: str | None = None
    pending_decision_id: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.pool_id, str) or not self.pool_id.strip():
            raise RuntimePoolJournalError("pool_id must be nonempty")
        _nonnegative_int("pool_generation", self.pool_generation)
        pool = _positive_int("pool_budget_bytes", self.pool_budget_bytes)
        reserve = _nonnegative_int("reserve_bytes", self.reserve_bytes)
        if self.status not in {ACTIVE, PREPARED, RECONCILIATION_REQUIRED}:
            raise RuntimePoolJournalError("unknown pool status")
        stable = dict(self.last_stable_component_budgets)
        if not stable or any(value < 0 for value in stable.values()):
            raise RuntimePoolJournalError("last stable component budgets are invalid")
        if self.status in {ACTIVE, PREPARED}:
            if self.component_budgets is None:
                raise RuntimePoolJournalError("active pool lacks component budgets")
            current = dict(self.component_budgets)
            if current != stable:
                raise RuntimePoolJournalError(
                    "active component budgets must be the last stable vector"
                )
            if sum(current.values()) + reserve != pool:
                raise RuntimePoolJournalError("active pool bytes are not conserved")
            if self.status == PREPARED:
                if not self.pending_transaction_digest or not self.pending_decision_id:
                    raise RuntimePoolJournalError(
                        "prepared pool lacks pending transaction identity"
                    )
            elif self.pending_transaction_digest or self.pending_decision_id:
                raise RuntimePoolJournalError(
                    "active pool must not carry a pending transaction"
                )
        elif self.component_budgets is not None:
            raise RuntimePoolJournalError(
                "unreconciled pool must not expose authoritative component budgets"
            )

    def body(self) -> Mapping[str, Any]:
        return {
            "schema_version": POOL_SCHEMA,
            "pool_id": self.pool_id,
            "pool_generation": self.pool_generation,
            "status": self.status,
            "pool_budget_bytes": self.pool_budget_bytes,
            "component_budgets": (
                None
                if self.component_budgets is None
                else dict(self.component_budgets)
            ),
            "reserve_bytes": self.reserve_bytes,
            "last_stable_component_budgets": dict(
                self.last_stable_component_budgets
            ),
            "last_transaction_terminal_digest": (
                self.last_transaction_terminal_digest
            ),
            "reconciliation_evidence_digest": self.reconciliation_evidence_digest,
            "pending_transaction_digest": self.pending_transaction_digest,
            "pending_decision_id": self.pending_decision_id,
        }

    def to_mapping(self) -> Mapping[str, Any]:
        body = dict(self.body())
        return {**body, "pool_state_digest": _digest(body)}

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RuntimePoolState":
        if not isinstance(value, Mapping):
            raise RuntimePoolJournalError("pool state must be an object")
        body = dict(value)
        claimed = body.pop("pool_state_digest", None)
        if claimed != _digest(body):
            raise RuntimePoolJournalError("pool state digest mismatch")
        if body.get("schema_version") != POOL_SCHEMA:
            raise RuntimePoolJournalError("unexpected pool state schema")
        component = body.get("component_budgets")
        stable = body.get("last_stable_component_budgets")
        return cls(
            pool_id=str(body.get("pool_id") or ""),
            pool_generation=_nonnegative_int(
                "pool_generation", body.get("pool_generation")
            ),
            status=str(body.get("status") or ""),
            pool_budget_bytes=_positive_int(
                "pool_budget_bytes", body.get("pool_budget_bytes")
            ),
            component_budgets=(
                None if component is None else _budgets(component)
            ),
            reserve_bytes=_nonnegative_int(
                "reserve_bytes", body.get("reserve_bytes")
            ),
            last_stable_component_budgets=_budgets(stable),
            last_transaction_terminal_digest=body.get(
                "last_transaction_terminal_digest"
            ),
            reconciliation_evidence_digest=body.get(
                "reconciliation_evidence_digest"
            ),
            pending_transaction_digest=body.get("pending_transaction_digest"),
            pending_decision_id=body.get("pending_decision_id"),
        )


def _paths(path: Path) -> tuple[Path, Path]:
    resolved = path.resolve()
    return resolved, resolved.with_name(f".{resolved.name}.lock")


def _read_unlocked(path: Path) -> RuntimePoolState | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimePoolJournalError(f"cannot read pool journal: {path}") from exc
    return RuntimePoolState.from_mapping(value)


def _write_unlocked(path: Path, state: RuntimePoolState) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    payload = _canonical(state.to_mapping()) + "\n"
    fd = os.open(temporary, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o666)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        try:
            temporary.unlink()
        except FileNotFoundError:
            pass


def _locked(path: Path):
    journal, lock = _paths(path)
    lock.parent.mkdir(parents=True, exist_ok=True)
    fd = os.open(lock, os.O_CREAT | os.O_RDWR, 0o666)
    fcntl.flock(fd, fcntl.LOCK_EX)
    return journal, fd


def _unlock(fd: int) -> None:
    fcntl.flock(fd, fcntl.LOCK_UN)
    os.close(fd)


def initialize_runtime_pool(
    path: Path,
    *,
    pool_id: str,
    pool_budget_bytes: int,
    component_budgets: Mapping[str, int],
    reserve_bytes: int,
) -> RuntimePoolState:
    rows = _budgets(component_budgets)
    proposed = RuntimePoolState(
        pool_id=pool_id,
        pool_generation=0,
        status=ACTIVE,
        pool_budget_bytes=pool_budget_bytes,
        component_budgets=rows,
        reserve_bytes=reserve_bytes,
        last_stable_component_budgets=rows,
    )
    journal, fd = _locked(path)
    try:
        existing = _read_unlocked(journal)
        if existing is not None:
            if existing.to_mapping() != proposed.to_mapping():
                raise RuntimePoolJournalError(
                    "pool journal already exists with different initialization"
                )
            return existing
        _write_unlocked(journal, proposed)
        return proposed
    finally:
        _unlock(fd)


def read_runtime_pool(path: Path, *, require_active: bool = False) -> RuntimePoolState:
    state = _read_unlocked(path.resolve())
    if state is None:
        raise RuntimePoolJournalError("pool journal does not exist")
    if require_active and state.status != ACTIVE:
        raise RuntimePoolJournalError("pool requires reconciliation")
    return state


def prepare_runtime_pool_transaction(
    path: Path,
    transaction: BudgetTransaction,
    *,
    decision_id: str,
) -> RuntimePoolState:
    if not isinstance(decision_id, str) or not decision_id.strip():
        raise RuntimePoolJournalError("decision_id must be nonempty")
    journal, fd = _locked(path)
    try:
        current = _read_unlocked(journal)
        if current is None:
            raise RuntimePoolJournalError("pool journal does not exist")
        if current.status == PREPARED:
            if (
                current.pending_transaction_digest
                == transaction.transaction_digest
                and current.pending_decision_id == decision_id
            ):
                return current
            raise RuntimePoolJournalError("pool already has a prepared transaction")
        if current.status != ACTIVE:
            raise RuntimePoolJournalError("transaction source pool is not active")
        if (
            current.pool_budget_bytes != transaction.pool_budget_bytes
            or current.component_budgets != transaction.source_budgets
            or current.reserve_bytes != transaction.current_reserve_bytes
        ):
            raise RuntimePoolJournalError("transaction source pool state is stale")
        prepared = RuntimePoolState(
            pool_id=current.pool_id,
            pool_generation=current.pool_generation + 1,
            status=PREPARED,
            pool_budget_bytes=current.pool_budget_bytes,
            component_budgets=current.component_budgets,
            reserve_bytes=current.reserve_bytes,
            last_stable_component_budgets=current.last_stable_component_budgets,
            last_transaction_terminal_digest=(
                current.last_transaction_terminal_digest
            ),
            reconciliation_evidence_digest=(
                current.reconciliation_evidence_digest
            ),
            pending_transaction_digest=transaction.transaction_digest,
            pending_decision_id=decision_id,
        )
        _write_unlocked(journal, prepared)
        return prepared
    finally:
        _unlock(fd)


def commit_transaction_terminal(
    path: Path,
    transaction: BudgetTransaction,
    terminal: Mapping[str, Any],
) -> RuntimePoolState:
    terminal_digest = _digest(terminal)
    journal, fd = _locked(path)
    try:
        current = _read_unlocked(journal)
        if current is None:
            raise RuntimePoolJournalError("pool journal does not exist")
        if (
            current.status == ACTIVE
            and current.last_transaction_terminal_digest == terminal_digest
        ):
            return current
        if current.status != PREPARED:
            raise RuntimePoolJournalError("transaction source pool is not prepared")
        if (
            current.pool_budget_bytes != transaction.pool_budget_bytes
            or current.component_budgets != transaction.source_budgets
            or current.reserve_bytes != transaction.current_reserve_bytes
            or current.pending_transaction_digest
            != transaction.transaction_digest
            or current.pending_decision_id != terminal.get("decision_id")
        ):
            raise RuntimePoolJournalError("prepared transaction source is stale")
        if (
            terminal.get("transaction_digest") != transaction.transaction_digest
            or terminal.get("candidate_id") != transaction.candidate_id
        ):
            raise RuntimePoolJournalError("transaction terminal identity mismatch")
        status = str(terminal.get("terminal_status") or "")
        if status == "TRANSACTION_CONVERGED":
            if (
                int(terminal.get("committed_reserve_bytes", -1))
                != transaction.target_reserve_bytes
                or int(terminal.get("target_reserve_bytes", -1))
                != transaction.target_reserve_bytes
            ):
                raise RuntimePoolJournalError(
                    "converged terminal reserve does not match transaction"
                )
            next_state = RuntimePoolState(
                pool_id=current.pool_id,
                pool_generation=current.pool_generation + 1,
                status=ACTIVE,
                pool_budget_bytes=current.pool_budget_bytes,
                component_budgets=transaction.target_budgets,
                reserve_bytes=transaction.target_reserve_bytes,
                last_stable_component_budgets=transaction.target_budgets,
                last_transaction_terminal_digest=terminal_digest,
            )
        elif status == "NO_ACTION_CONFIRMED" or (
            status == "PRE_ACTUATION_FAILED"
            and int(terminal.get("budget_command_count", -1)) == 0
        ):
            next_state = RuntimePoolState(
                pool_id=current.pool_id,
                pool_generation=current.pool_generation + 1,
                status=ACTIVE,
                pool_budget_bytes=current.pool_budget_bytes,
                component_budgets=current.component_budgets,
                reserve_bytes=current.reserve_bytes,
                last_stable_component_budgets=current.last_stable_component_budgets,
                last_transaction_terminal_digest=terminal_digest,
            )
        else:
            conservative_reserve = _nonnegative_int(
                "committed_reserve_bytes",
                terminal.get("committed_reserve_bytes", 0),
            )
            next_state = RuntimePoolState(
                pool_id=current.pool_id,
                pool_generation=current.pool_generation + 1,
                status=RECONCILIATION_REQUIRED,
                pool_budget_bytes=current.pool_budget_bytes,
                component_budgets=None,
                reserve_bytes=conservative_reserve,
                last_stable_component_budgets=current.last_stable_component_budgets,
                last_transaction_terminal_digest=terminal_digest,
            )
        _write_unlocked(journal, next_state)
        return next_state
    finally:
        _unlock(fd)


def reconcile_runtime_pool(
    path: Path,
    *,
    component_budgets: Mapping[str, int],
    evidence_digest: str,
) -> RuntimePoolState:
    if not isinstance(evidence_digest, str) or not evidence_digest.strip():
        raise RuntimePoolJournalError("reconciliation evidence digest is required")
    rows = _budgets(component_budgets)
    journal, fd = _locked(path)
    try:
        current = _read_unlocked(journal)
        if current is None or current.status != RECONCILIATION_REQUIRED:
            raise RuntimePoolJournalError("pool does not require reconciliation")
        if set(dict(rows)) != set(dict(current.last_stable_component_budgets)):
            raise RuntimePoolJournalError("reconciliation component set drifted")
        reserve = current.pool_budget_bytes - sum(dict(rows).values())
        if reserve < 0:
            raise RuntimePoolJournalError("reconciled components overcommit the pool")
        next_state = RuntimePoolState(
            pool_id=current.pool_id,
            pool_generation=current.pool_generation + 1,
            status=ACTIVE,
            pool_budget_bytes=current.pool_budget_bytes,
            component_budgets=rows,
            reserve_bytes=reserve,
            last_stable_component_budgets=rows,
            last_transaction_terminal_digest=(
                current.last_transaction_terminal_digest
            ),
            reconciliation_evidence_digest=evidence_digest,
        )
        _write_unlocked(journal, next_state)
        return next_state
    finally:
        _unlock(fd)
