"""Lower one projected budget cut into the exact transaction protocol.

The semantic target projector may produce a geometry-derived intermediate that
is not a member of the frozen coarse candidate lattice.  This module does not
invent a new execution path: it constructs the same reserve-aware
``RuntimeBudgetProjection`` consumed by the existing transaction compiler,
using component-opaque transition bindings captured before actuation.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Tuple

from gmm.online.transaction import (
    RESERVE_ACCOUNT,
    BudgetTransaction,
    ComponentTransitionBinding,
    compile_budget_transaction,
)
from gmm.runtime_scaling import (
    RuntimeBudgetProjection,
    RuntimeBudgetVector,
    RuntimeComponentOpportunity,
)


class ProjectedTransactionError(ValueError):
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
        raise ProjectedTransactionError(
            "projected transaction input must be finite JSON"
        ) from exc


def _allocation_ledger(
    current: Mapping[str, int],
    target: Mapping[str, int],
    *,
    current_reserve_bytes: int,
) -> Tuple[Tuple[str, str, int], ...]:
    donors = [[name, current[name] - target[name]] for name in sorted(current)]
    donors = [item for item in donors if item[1] > 0]
    receivers = [[name, target[name] - current[name]] for name in sorted(current)]
    receivers = [item for item in receivers if item[1] > 0]
    ledger = []
    donor_index = receiver_index = 0
    while donor_index < len(donors) and receiver_index < len(receivers):
        source, available = donors[donor_index]
        destination, needed = receivers[receiver_index]
        moved = min(available, needed)
        if moved > 0:
            ledger.append((str(source), str(destination), int(moved)))
        donors[donor_index][1] -= moved
        receivers[receiver_index][1] -= moved
        if donors[donor_index][1] == 0:
            donor_index += 1
        if receivers[receiver_index][1] == 0:
            receiver_index += 1
    for source, remaining in donors:
        if remaining > 0:
            ledger.append((str(source), RESERVE_ACCOUNT, int(remaining)))
    reserve_debit = 0
    for destination, remaining in receivers:
        if remaining > 0:
            reserve_debit += int(remaining)
            ledger.append((RESERVE_ACCOUNT, str(destination), int(remaining)))
    if reserve_debit > current_reserve_bytes:
        raise ProjectedTransactionError(
            "projected receiver overdraws the current reserve"
        )
    return tuple(ledger)


@dataclass(frozen=True)
class ProjectedTransactionBinding:
    semantic_projected_candidate_id: str
    execution_candidate_id: str
    runtime_vector: RuntimeBudgetVector
    transaction: BudgetTransaction

    def public_projection(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.projected-budget-transaction-binding.v1",
            "semantic_projected_candidate_id": (
                self.semantic_projected_candidate_id
            ),
            "execution_candidate_id": self.execution_candidate_id,
            "target_budgets": dict(self.transaction.target_budgets),
            "target_reserve_bytes": self.transaction.target_reserve_bytes,
            "transaction_digest": self.transaction.transaction_digest,
            "execution_protocol": "EXISTING_EXACT_DONOR_FIRST_TRANSACTION",
            "side_effects": False,
        }


def compile_projected_budget_transaction(
    *,
    projected_candidate: Mapping[str, Any],
    current_budgets: Mapping[str, int],
    pool_budget_bytes: int,
    transition_bindings: Mapping[str, ComponentTransitionBinding],
) -> ProjectedTransactionBinding:
    """Compile a dynamic intermediate with byte-exact reserve accounting."""

    semantic_id = str(projected_candidate.get("candidate_id") or "")
    raw_target = projected_candidate.get("budgets")
    if not semantic_id or not isinstance(raw_target, Mapping):
        raise ProjectedTransactionError("projected candidate is malformed")
    current = {str(name): int(value) for name, value in current_budgets.items()}
    target = {str(name): int(value) for name, value in raw_target.items()}
    if not current or set(current) != set(target):
        raise ProjectedTransactionError("projected budget domains differ")
    if any(value < 0 for value in (*current.values(), *target.values())):
        raise ProjectedTransactionError("projected budgets must be nonnegative")
    pool = int(pool_budget_bytes)
    current_reserve = pool - sum(current.values())
    target_reserve = pool - sum(target.values())
    claimed_reserve = int(projected_candidate.get("reserve_bytes", -1))
    if min(current_reserve, target_reserve) < 0 or claimed_reserve != target_reserve:
        raise ProjectedTransactionError(
            "projected candidate does not conserve the global pool"
        )
    if current == target:
        raise ProjectedTransactionError("projected transaction is a no-op")

    identity = {
        "semantic_projected_candidate_id": semantic_id,
        "target_budgets": dict(sorted(target.items())),
        "target_reserve_bytes": target_reserve,
    }
    execution_id = (
        "exec:"
        + hashlib.sha256(_canonical(identity).encode("utf-8")).hexdigest()[:20]
    )
    ledger = _allocation_ledger(
        current,
        target,
        current_reserve_bytes=current_reserve,
    )
    projection = RuntimeBudgetProjection(
        candidate_id=execution_id,
        budgets=tuple(sorted(target.items())),
        admitted=True,
        reason="EXACT_TARGET_ADMITTED",
        opportunities=tuple(
            RuntimeComponentOpportunity(
                component_id=component,
                current_budget_bytes=current[component],
                candidate_budget_bytes=target[component],
                anonymous_work_mass=0.0,
                objective_improvement=0.0,
                opportunity_per_work=0.0,
            )
            for component in sorted(current)
        ),
        allocation_ledger=ledger,
        pool_budget_bytes=pool,
        current_reserve_bytes=current_reserve,
        candidate_reserve_bytes=target_reserve,
    )
    transaction = compile_budget_transaction(projection, transition_bindings)
    return ProjectedTransactionBinding(
        semantic_projected_candidate_id=semantic_id,
        execution_candidate_id=execution_id,
        runtime_vector=RuntimeBudgetVector.create(execution_id, target),
        transaction=transaction,
    )
