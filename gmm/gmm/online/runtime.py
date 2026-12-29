"""Two-phase coordinator for one global budget transaction."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping

from gmm.online.transaction import (
    BudgetTransaction,
    RuntimeTransactionAdapter,
    execute_budget_transaction,
)
from gmm.online.pool import (
    commit_transaction_terminal,
    prepare_runtime_pool_transaction,
)


def execute_journaled_runtime_transaction(
    *,
    pool_journal_path: Path,
    transaction: BudgetTransaction,
    adapter: RuntimeTransactionAdapter,
    decision_id: str,
    refresh_donor_preview_on_state_drift: bool = False,
) -> Mapping[str, Any]:
    """Prepare the global pool, execute components, then resolve the pool.

    A crash after prepare leaves the pool visibly ``PREPARED`` and therefore
    blocks every competing allocation until explicit recovery.  The function
    never clears such a state speculatively.
    """

    prepared = prepare_runtime_pool_transaction(
        pool_journal_path,
        transaction,
        decision_id=decision_id,
    )
    terminal = execute_budget_transaction(
        transaction,
        adapter=adapter,
        decision_id=decision_id,
        refresh_donor_binding_on_epoch_drift=(
            refresh_donor_preview_on_state_drift
        ),
    )
    resolved = commit_transaction_terminal(
        pool_journal_path,
        transaction,
        terminal,
    )
    return {
        "schema_version": "ame.journaled-runtime-transaction.v1",
        "candidate_id": transaction.candidate_id,
        "decision_id": decision_id,
        "transaction_digest": transaction.transaction_digest,
        "prepared_pool_state": prepared.to_mapping(),
        "component_terminal": terminal,
        "resolved_pool_state": resolved.to_mapping(),
    }
