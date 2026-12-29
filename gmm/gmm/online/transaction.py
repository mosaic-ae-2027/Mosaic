"""Component-neutral compilation and execution of global budget moves.

The GMM consumes opaque bindings issued by each CMM.  It never inspects a
component's cache layout, eviction groups, request phases, or native planner
output.  A transaction is donor-first so newly released bytes are credited
before any receiver is allowed to grow.
"""

from __future__ import annotations

import hashlib
import json
import time
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Protocol, Sequence, Tuple


RESERVE_ACCOUNT = "__reserve__"
EXACT = "EXACT"
INFEASIBLE = "INFEASIBLE"


class BudgetTransactionError(ValueError):
    pass


class BudgetTransactionExecutionError(RuntimeError):
    pass


def _canonical(value: Any) -> str:
    try:
        return json.dumps(
            value, sort_keys=True, separators=(",", ":"), allow_nan=False
        )
    except (TypeError, ValueError) as exc:
        raise BudgetTransactionError("transaction must be finite JSON") from exc


@dataclass(frozen=True)
class ComponentTransitionBinding:
    """Opaque proof that one component can move to one byte target.

    ``action_certificate`` is an adapter-owned digest.  Its contents are not
    visible to the GMM; the same adapter may use it to prove that a refreshed
    private plan is equivalent immediately before actuation.
    """

    component_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    budget_generation: int
    physical_epoch: str
    feasibility: str
    action_certificate: str | None = None

    def __post_init__(self) -> None:
        if not self.component_id:
            raise BudgetTransactionError("component id is empty")
        if min(self.source_budget_bytes, self.target_budget_bytes) < 0:
            raise BudgetTransactionError("component budgets must be nonnegative")
        if self.budget_generation < 0:
            raise BudgetTransactionError("budget generation is negative")
        if not self.physical_epoch:
            raise BudgetTransactionError("physical epoch is empty")
        if self.feasibility not in {EXACT, INFEASIBLE}:
            raise BudgetTransactionError("transition feasibility is invalid")
        if self.feasibility == EXACT and self.target_budget_bytes < self.source_budget_bytes:
            certificate = self.action_certificate or ""
            if len(certificate) != 64 or any(
                character not in "0123456789abcdef" for character in certificate
            ):
                raise BudgetTransactionError(
                    "an exact donor transition needs an opaque SHA-256 certificate"
                )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-transition-binding.v1",
            "component_id": self.component_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "budget_generation": self.budget_generation,
            "physical_epoch": self.physical_epoch,
            "feasibility": self.feasibility,
            "action_certificate": self.action_certificate,
            "component_private_state_exposed": False,
        }


@dataclass(frozen=True)
class BudgetTransactionStep:
    ordinal: int
    kind: str
    component_id: str | None = None
    source_budget_bytes: int | None = None
    target_budget_bytes: int | None = None
    expected_release_bytes: int = 0
    source_physical_epoch: str | None = None

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "ordinal": self.ordinal,
            "kind": self.kind,
            "component_id": self.component_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "expected_release_bytes": self.expected_release_bytes,
            # Retain the wire field while its producer is renamed.
            "source_state_digest": self.source_physical_epoch,
        }


@dataclass(frozen=True)
class BudgetTransaction:
    candidate_id: str
    pool_budget_bytes: int
    current_reserve_bytes: int
    target_reserve_bytes: int
    source_budgets: Tuple[Tuple[str, int], ...]
    target_budgets: Tuple[Tuple[str, int], ...]
    source_physical_epochs: Tuple[Tuple[str, str], ...]
    source_budget_generations: Tuple[Tuple[str, int], ...]
    donor_action_certificates: Tuple[Tuple[str, str], ...]
    allocation_ledger: Tuple[Tuple[str, str, int], ...]
    steps: Tuple[BudgetTransactionStep, ...]
    transaction_digest: str

    @property
    def source_state_digests(self) -> Tuple[Tuple[str, str], ...]:
        """Temporary wire-compatible spelling for persisted experiment data."""

        return self.source_physical_epochs

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.runtime-allocation-transaction.v1",
            "candidate_id": self.candidate_id,
            "pool_budget_bytes": self.pool_budget_bytes,
            "current_reserve_bytes": self.current_reserve_bytes,
            "target_reserve_bytes": self.target_reserve_bytes,
            "source_budgets": dict(self.source_budgets),
            "target_budgets": dict(self.target_budgets),
            "source_state_digests": dict(self.source_physical_epochs),
            "source_budget_generations": dict(self.source_budget_generations),
            "allocation_ledger": [
                {"source": source, "destination": destination, "bytes": moved}
                for source, destination, moved in self.allocation_ledger
            ],
            "steps": [step.to_mapping() for step in self.steps],
            "transaction_digest": self.transaction_digest,
            "actuation": None,
            "side_effects": False,
        }


def _validate_ledger(
    source_budgets: Mapping[str, int],
    target_budgets: Mapping[str, int],
    current_reserve: int,
    target_reserve: int,
    ledger: Sequence[Tuple[str, str, int]],
) -> None:
    accounts = set(source_budgets) | {RESERVE_ACCOUNT}
    net = {account: 0 for account in accounts}
    for source, destination, moved in ledger:
        if source not in accounts or destination not in accounts or source == destination:
            raise BudgetTransactionError("allocation ledger account is invalid")
        if isinstance(moved, bool) or not isinstance(moved, int) or moved <= 0:
            raise BudgetTransactionError("allocation ledger bytes are invalid")
        net[source] -= moved
        net[destination] += moved
    for component, source in source_budgets.items():
        if net[component] != target_budgets[component] - source:
            raise BudgetTransactionError(
                f"allocation ledger does not balance component: {component}"
            )
    if net[RESERVE_ACCOUNT] != target_reserve - current_reserve:
        raise BudgetTransactionError("allocation ledger does not balance reserve")


def compile_budget_transaction(
    projection: Any,
    bindings: Mapping[str, ComponentTransitionBinding],
) -> BudgetTransaction:
    """Compile an admitted global projection from opaque CMM bindings."""

    if not bool(getattr(projection, "admitted", False)):
        raise BudgetTransactionError("projection is not physically admitted")
    pool = getattr(projection, "pool_budget_bytes", None)
    current_reserve = getattr(projection, "current_reserve_bytes", None)
    target_reserve = getattr(projection, "candidate_reserve_bytes", None)
    if not all(
        isinstance(value, int) and not isinstance(value, bool) and value >= 0
        for value in (pool, current_reserve, target_reserve)
    ) or int(pool) <= 0:
        raise BudgetTransactionError("projection lacks reserve-aware accounting")

    opportunities = tuple(getattr(projection, "opportunities", ()))
    source = {str(item.component_id): int(item.current_budget_bytes) for item in opportunities}
    target = {str(item.component_id): int(item.candidate_budget_bytes) for item in opportunities}
    if not source or set(source) != set(target):
        raise BudgetTransactionError("projection component opportunities are incomplete")
    if sum(source.values()) + int(current_reserve) != int(pool):
        raise BudgetTransactionError("source vector does not conserve pool")
    if sum(target.values()) + int(target_reserve) != int(pool):
        raise BudgetTransactionError("target vector does not conserve pool")

    ledger = tuple(
        (str(src), str(dst), int(moved))
        for src, dst, moved in getattr(projection, "allocation_ledger", ())
    )
    _validate_ledger(source, target, int(current_reserve), int(target_reserve), ledger)

    normalized = {str(name): binding for name, binding in bindings.items()}
    if set(normalized) != set(source):
        raise BudgetTransactionError("component binding set does not match projection")
    for component, binding in normalized.items():
        if (
            binding.component_id != component
            or binding.source_budget_bytes != source[component]
            or binding.target_budget_bytes != target[component]
        ):
            raise BudgetTransactionError(f"component transition binding is stale: {component}")
        if binding.feasibility != EXACT:
            raise BudgetTransactionError(f"component target is not exact: {component}")

    steps: list[BudgetTransactionStep] = []

    def add(kind: str, **values: Any) -> None:
        steps.append(BudgetTransactionStep(len(steps), kind, **values))

    add("REVALIDATE_ALL_SOURCES")
    for component in sorted(source):
        if target[component] < source[component]:
            add(
                "SHRINK_DONOR_TO_STRONG_TERMINAL",
                component_id=component,
                source_budget_bytes=source[component],
                target_budget_bytes=target[component],
                expected_release_bytes=source[component] - target[component],
                source_physical_epoch=normalized[component].physical_epoch,
            )
    add("CREDIT_ACTUAL_DONOR_RELEASES")
    for component in sorted(source):
        if target[component] > source[component]:
            add(
                "GROW_RECEIVER_FROM_CREDITED_BYTES",
                component_id=component,
                source_budget_bytes=source[component],
                target_budget_bytes=target[component],
            )
    add("COMMIT_GLOBAL_RESERVE")

    epochs = tuple(sorted((name, value.physical_epoch) for name, value in normalized.items()))
    generations = tuple(sorted((name, value.budget_generation) for name, value in normalized.items()))
    certificates = tuple(
        sorted(
            (name, str(value.action_certificate))
            for name, value in normalized.items()
            if target[name] < source[name]
        )
    )
    body = {
        "candidate_id": str(projection.candidate_id),
        "pool_budget_bytes": int(pool),
        "current_reserve_bytes": int(current_reserve),
        "target_reserve_bytes": int(target_reserve),
        "source_budgets": source,
        "target_budgets": target,
        "source_state_digests": dict(epochs),
        "source_budget_generations": dict(generations),
        "allocation_ledger": ledger,
        "steps": [step.to_mapping() for step in steps],
    }
    digest = hashlib.sha256(_canonical(body).encode("utf-8")).hexdigest()
    return BudgetTransaction(
        candidate_id=str(projection.candidate_id),
        pool_budget_bytes=int(pool),
        current_reserve_bytes=int(current_reserve),
        target_reserve_bytes=int(target_reserve),
        source_budgets=tuple(sorted(source.items())),
        target_budgets=tuple(sorted(target.items())),
        source_physical_epochs=epochs,
        source_budget_generations=generations,
        donor_action_certificates=certificates,
        allocation_ledger=ledger,
        steps=tuple(steps),
        transaction_digest=digest,
    )


class RuntimeTransactionAdapter(Protocol):
    def capture_transition_bindings(
        self, targets: Mapping[str, int]
    ) -> Mapping[str, ComponentTransitionBinding]: ...

    def commit_budget(
        self, component_id: str, target: int, generation: int, decision_id: str
    ) -> Mapping[str, Any]: ...

    def wait_budget(self, component_id: str, command: Mapping[str, Any]) -> Mapping[str, Any]: ...
    def read_existing_command(self, component_id: str) -> Mapping[str, Any] | None: ...
    def read_existing_terminal(self, component_id: str) -> Mapping[str, Any] | None: ...
    def observe_transition_terminal(
        self,
        component_id: str,
        *,
        source_budget_bytes: int,
        target_budget_bytes: int,
        started_at_monotonic_ns: int,
        finished_at_monotonic_ns: int,
    ) -> None: ...


def _validate_terminal(
    terminal: Mapping[str, Any], *, target_budget_bytes: int, expected_generation: int
) -> None:
    if not (
        terminal.get("terminal_status") == "CONVERGED"
        and terminal.get("strong_terminal") is True
        and int(terminal.get("requested_total_bytes", -1)) == target_budget_bytes
        and int(terminal.get("applied_budget_generation", -1)) == expected_generation
    ):
        raise BudgetTransactionExecutionError("component did not reach its strong target terminal")
    physical = terminal.get("physical_state") or {}
    mapped = physical.get("mapped_resident_bytes")
    if not (
        int(physical.get("desired_total_bytes", -1)) == target_budget_bytes
        and int(physical.get("applied_total_bytes", -1)) == target_budget_bytes
        and physical.get("in_shrink") is False
        and physical.get("target_total_bytes") is None
        and int(physical.get("used_bytes", target_budget_bytes + 1))
        + int(physical.get("prealloc_bytes", 0)) <= target_budget_bytes
        and (mapped is None or int(mapped) <= target_budget_bytes)
    ):
        raise BudgetTransactionExecutionError("strong terminal is not physically converged")


def _validate_previous(
    component: str,
    source_budget: int,
    generation: int,
    command: Mapping[str, Any] | None,
    terminal: Mapping[str, Any] | None,
) -> None:
    if command is None:
        if terminal is not None:
            raise BudgetTransactionExecutionError(f"terminal exists without a command: {component}")
        return
    if terminal is None:
        raise BudgetTransactionExecutionError(f"previous budget command has no terminal: {component}")
    if not (
        str(command.get("component_instance_id")) == component
        and int(command.get("budget_generation", -1)) == generation
        and int(command.get("requested_total_bytes", -1)) == source_budget
        and terminal.get("terminal_status") == "CONVERGED"
        and terminal.get("strong_terminal") is True
        and terminal.get("command_digest") == command.get("command_digest")
        and int(terminal.get("applied_budget_generation", -1)) == generation
        and int(terminal.get("requested_total_bytes", -1)) == source_budget
    ):
        raise BudgetTransactionExecutionError(
            f"previous budget protocol is not strongly converged: {component}"
        )
    _validate_terminal(
        terminal,
        target_budget_bytes=source_budget,
        expected_generation=generation,
    )


def execute_budget_transaction(
    transaction: BudgetTransaction,
    *,
    adapter: RuntimeTransactionAdapter,
    decision_id: str,
    refresh_donor_binding_on_epoch_drift: bool = False,
) -> Mapping[str, Any]:
    """Revalidate once, then execute donors before receivers."""

    started_ns = time.monotonic_ns()
    source = dict(transaction.source_budgets)
    target = dict(transaction.target_budgets)
    generations = dict(transaction.source_budget_generations)
    epochs = dict(transaction.source_physical_epochs)
    certificates = dict(transaction.donor_action_certificates)
    donors = [name for name in sorted(source) if target[name] < source[name]]
    receivers = [name for name in sorted(source) if target[name] > source[name]]
    records: list[Mapping[str, Any]] = []
    evidence: list[Mapping[str, Any]] = []
    confirmed_credit = transaction.current_reserve_bytes
    consumed_credit = 0
    command_count = 0

    def publish_transition_feedback(record: dict[str, Any]) -> None:
        """Return one generic strong-terminal duration to the owning CMM.

        Profile learning is advisory and must never turn an already converged
        physical action into a failed global transaction.  An adapter error is
        therefore retained in the transaction artifact and retried through
        later observations rather than violating the committed byte ledger.
        """

        observer = getattr(adapter, "observe_transition_terminal", None)
        if not callable(observer):
            record["transition_feedback_status"] = "UNSUPPORTED"
            return
        try:
            observer(
                str(record["component_id"]),
                source_budget_bytes=int(record["source_budget_bytes"]),
                target_budget_bytes=int(record["target_budget_bytes"]),
                started_at_monotonic_ns=int(record["started_at_monotonic_ns"]),
                finished_at_monotonic_ns=int(record["finished_at_monotonic_ns"]),
            )
            record["transition_feedback_status"] = "OBSERVED"
        except Exception as exc:  # learning cannot roll back physical state
            record["transition_feedback_status"] = "FAILED"
            record["transition_feedback_error"] = f"{type(exc).__name__}: {exc}"

    def result(status: str, error: str | None = None) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.runtime-allocation-transaction-terminal.v1",
            "candidate_id": transaction.candidate_id,
            "transaction_digest": transaction.transaction_digest,
            "decision_id": decision_id,
            "terminal_status": status,
            "component_terminals": records,
            "budget_command_count": command_count,
            "receiver_command_count": sum(row["phase"] == "RECEIVER" for row in records),
            "confirmed_credit_bytes": confirmed_credit,
            "consumed_credit_bytes": consumed_credit,
            "committed_reserve_bytes": confirmed_credit - consumed_credit,
            "target_reserve_bytes": transaction.target_reserve_bytes,
            "revalidation_evidence": evidence,
            "error": error,
            "started_at_monotonic_ns": started_ns,
            "finished_at_monotonic_ns": time.monotonic_ns(),
        }

    try:
        if not decision_id:
            raise BudgetTransactionExecutionError("decision_id must be nonempty")
        for component in source:
            _validate_previous(
                component,
                source[component],
                generations[component],
                adapter.read_existing_command(component),
                adapter.read_existing_terminal(component),
            )
        refreshed = adapter.capture_transition_bindings(target)
        if set(refreshed) != set(source):
            raise BudgetTransactionExecutionError("revalidation component set drifted")
        for component, binding in refreshed.items():
            if (
                binding.source_budget_bytes != source[component]
                or binding.target_budget_bytes != target[component]
                or binding.budget_generation != generations[component]
            ):
                raise BudgetTransactionExecutionError(
                    f"revalidation source binding drifted: {component}"
                )
            donor = component in donors
            drifted = binding.physical_epoch != epochs[component]
            if binding.feasibility != EXACT:
                raise BudgetTransactionExecutionError(
                    f"revalidated target is not exact: {component}"
                )
            mode = "ORIGINAL_STATE_DIGEST"
            if donor and drifted:
                if not refresh_donor_binding_on_epoch_drift:
                    raise BudgetTransactionExecutionError(
                        f"revalidation source binding drifted: {component}"
                    )
                mode = "REFRESHED_EXACT_DONOR_PREVIEW"
            evidence.append(
                {
                    "component_id": component,
                    "donor": donor,
                    "mode": mode,
                    "original_state_digest": epochs[component],
                    "revalidated_state_digest": binding.physical_epoch,
                    "state_digest_drifted": drifted,
                    "source_budget_bytes": source[component],
                    "target_budget_bytes": target[component],
                    "budget_generation": generations[component],
                    "refreshed_preview_status": "EXACT_EVICTABLE_ONLY" if donor else None,
                    "certified_eviction_set_fingerprint": certificates.get(component),
                    "revalidated_eviction_set_fingerprint": binding.action_certificate,
                }
            )
        if not donors and not receivers:
            return result("NO_ACTION_CONFIRMED")
        for component in donors:
            expected_generation = generations[component] + 1
            command_count += 1
            record: dict[str, Any] = {
                "phase": "DONOR",
                "component_id": component,
                "source_budget_bytes": source[component],
                "target_budget_bytes": target[component],
                "expected_generation": expected_generation,
                "command": None,
                "terminal": None,
            }
            records.append(record)
            record["started_at_monotonic_ns"] = time.monotonic_ns()
            command = dict(
                adapter.commit_budget(
                    component,
                    target[component],
                    expected_generation,
                    decision_id,
                )
            )
            record["command"] = command
            terminal = dict(adapter.wait_budget(component, command))
            record["terminal"] = terminal
            record["finished_at_monotonic_ns"] = time.monotonic_ns()
            record["elapsed_seconds"] = (
                int(record["finished_at_monotonic_ns"])
                - int(record["started_at_monotonic_ns"])
            ) / 1_000_000_000
            _validate_terminal(
                terminal,
                target_budget_bytes=target[component],
                expected_generation=expected_generation,
            )
            publish_transition_feedback(record)
            confirmed_credit += source[component] - target[component]
        if sum(target[name] - source[name] for name in receivers) > confirmed_credit:
            raise BudgetTransactionExecutionError("confirmed donor credit cannot fund receiver targets")
        for component in receivers:
            growth = target[component] - source[component]
            expected_generation = generations[component] + 1
            consumed_credit += growth
            command_count += 1
            record = {
                "phase": "RECEIVER",
                "component_id": component,
                "source_budget_bytes": source[component],
                "target_budget_bytes": target[component],
                "expected_generation": expected_generation,
                "command": None,
                "terminal": None,
            }
            records.append(record)
            record["started_at_monotonic_ns"] = time.monotonic_ns()
            command = dict(
                adapter.commit_budget(
                    component,
                    target[component],
                    expected_generation,
                    decision_id,
                )
            )
            record["command"] = command
            terminal = dict(adapter.wait_budget(component, command))
            record["terminal"] = terminal
            record["finished_at_monotonic_ns"] = time.monotonic_ns()
            record["elapsed_seconds"] = (
                int(record["finished_at_monotonic_ns"])
                - int(record["started_at_monotonic_ns"])
            ) / 1_000_000_000
            _validate_terminal(
                terminal,
                target_budget_bytes=target[component],
                expected_generation=expected_generation,
            )
            publish_transition_feedback(record)
        if confirmed_credit - consumed_credit != transaction.target_reserve_bytes:
            raise BudgetTransactionExecutionError("terminal reserve differs from compiled target")
        return result("TRANSACTION_CONVERGED")
    except Exception as exc:  # fail closed before receivers whenever possible
        status = (
            "PRE_ACTUATION_FAILED"
            if command_count == 0
            else "DONOR_PHASE_FAILED"
            if not any(row["phase"] == "RECEIVER" for row in records)
            else "RECEIVER_PHASE_FAILED_CONSERVATIVE"
        )
        return result(status, f"{type(exc).__name__}: {exc}")
