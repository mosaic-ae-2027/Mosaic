import json

import pytest

from gmm.online.transaction import BudgetTransaction
from gmm.online.pool import (
    ACTIVE,
    PREPARED,
    RECONCILIATION_REQUIRED,
    RuntimePoolJournalError,
    commit_transaction_terminal,
    initialize_runtime_pool,
    prepare_runtime_pool_transaction,
    read_runtime_pool,
    reconcile_runtime_pool,
)


def _transaction():
    return BudgetTransaction(
        candidate_id="parentward",
        pool_budget_bytes=300,
        current_reserve_bytes=0,
        target_reserve_bytes=10,
        source_budgets=(("child", 200), ("parent", 100)),
        target_budgets=(("child", 170), ("parent", 120)),
        source_physical_epochs=(("child", "child-state"), ("parent", "parent-state")),
        source_budget_generations=(("child", 1), ("parent", 1)),
        donor_action_certificates=(("child", "a" * 64),),
        allocation_ledger=(
            ("child", "parent", 20),
            ("child", "__reserve__", 10),
        ),
        steps=(),
        transaction_digest="c" * 64,
    )


def _initialize(path):
    return initialize_runtime_pool(
        path,
        pool_id="gpu0-kv",
        pool_budget_bytes=300,
        component_budgets={"parent": 100, "child": 200},
        reserve_bytes=0,
    )


def _terminal(status="TRANSACTION_CONVERGED"):
    return {
        "candidate_id": "parentward",
        "transaction_digest": "c" * 64,
        "terminal_status": status,
        "decision_id": "decision-1",
        "committed_reserve_bytes": 10,
        "target_reserve_bytes": 10,
    }


def test_successful_transaction_atomically_advances_the_authoritative_pool(tmp_path):
    path = tmp_path / "pool.json"
    initial = _initialize(path)
    prepared = prepare_runtime_pool_transaction(
        path, _transaction(), decision_id="decision-1"
    )

    committed = commit_transaction_terminal(path, _transaction(), _terminal())
    reread = read_runtime_pool(path, require_active=True)

    assert initial.pool_generation == 0
    assert prepared.status == PREPARED
    assert prepared.pool_generation == 1
    assert committed.status == ACTIVE
    assert committed.pool_generation == 2
    assert dict(committed.component_budgets) == {"child": 170, "parent": 120}
    assert committed.reserve_bytes == 10
    assert reread.to_mapping() == committed.to_mapping()


def test_stale_transaction_source_cannot_overwrite_a_new_pool_generation(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    prepare_runtime_pool_transaction(path, _transaction(), decision_id="decision-1")
    commit_transaction_terminal(path, _transaction(), _terminal())

    with pytest.raises(RuntimePoolJournalError, match="source pool state is stale"):
        prepare_runtime_pool_transaction(
            path, _transaction(), decision_id="decision-2"
        )


def test_partial_failure_blocks_allocation_until_explicit_reconciliation(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    prepare_runtime_pool_transaction(path, _transaction(), decision_id="decision-1")

    failed = commit_transaction_terminal(
        path,
        _transaction(),
        _terminal("DONOR_PHASE_FAILED"),
    )

    assert failed.status == RECONCILIATION_REQUIRED
    assert failed.component_budgets is None
    assert failed.reserve_bytes == 10
    with pytest.raises(RuntimePoolJournalError, match="requires reconciliation"):
        read_runtime_pool(path, require_active=True)

    reconciled = reconcile_runtime_pool(
        path,
        component_budgets={"child": 170, "parent": 100},
        evidence_digest="strong-cross-component-state",
    )
    assert reconciled.status == ACTIVE
    assert reconciled.pool_generation == 3
    assert dict(reconciled.component_budgets) == {"child": 170, "parent": 100}
    assert reconciled.reserve_bytes == 30


def test_reconciliation_rejects_an_overcommitted_observed_vector(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    prepare_runtime_pool_transaction(path, _transaction(), decision_id="decision-1")
    commit_transaction_terminal(
        path,
        _transaction(),
        _terminal("RECEIVER_PHASE_FAILED_CONSERVATIVE"),
    )

    with pytest.raises(RuntimePoolJournalError, match="overcommit"):
        reconcile_runtime_pool(
            path,
            component_budgets={"child": 210, "parent": 100},
            evidence_digest="evidence",
        )


def test_pool_digest_tampering_fails_closed(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    value = json.loads(path.read_text())
    value["reserve_bytes"] = 1
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(RuntimePoolJournalError, match="digest mismatch"):
        read_runtime_pool(path)


def test_prepared_pool_excludes_a_competing_transaction(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    first = prepare_runtime_pool_transaction(
        path, _transaction(), decision_id="decision-1"
    )

    repeated = prepare_runtime_pool_transaction(
        path, _transaction(), decision_id="decision-1"
    )
    assert repeated.to_mapping() == first.to_mapping()
    with pytest.raises(RuntimePoolJournalError, match="already has a prepared"):
        prepare_runtime_pool_transaction(
            path, _transaction(), decision_id="decision-2"
        )


def test_pool_journal_accepts_component_owned_zero_budget(tmp_path):
    state = initialize_runtime_pool(
        tmp_path / "zero-pool.json",
        pool_id="heterogeneous-gpu0",
        pool_budget_bytes=100,
        component_budgets={"atomic": 0, "interval": 80},
        reserve_bytes=20,
    )
    assert dict(state.component_budgets) == {"atomic": 0, "interval": 80}
