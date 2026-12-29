from dataclasses import replace

import pytest

from gmm.online.transaction import (
    EXACT,
    BudgetTransactionError,
    ComponentTransitionBinding,
    compile_budget_transaction,
    execute_budget_transaction,
)
from gmm.runtime_scaling import RuntimeBudgetProjection, RuntimeComponentOpportunity


def _opportunity(component, current, target):
    return RuntimeComponentOpportunity(
        component_id=component,
        current_budget_bytes=current,
        candidate_budget_bytes=target,
        anonymous_work_mass=0.0,
        objective_improvement=0.0,
        opportunity_per_work=0.0,
    )


def _projection():
    return RuntimeBudgetProjection(
        candidate_id="shift",
        budgets=(("a", 70), ("b", 120)),
        admitted=True,
        reason="ADMITTED",
        opportunities=(_opportunity("a", 100, 70), _opportunity("b", 100, 120)),
        allocation_ledger=(("a", "b", 20), ("a", "__reserve__", 10)),
        pool_budget_bytes=200,
        current_reserve_bytes=0,
        candidate_reserve_bytes=10,
    )


def _bindings(*, donor_epoch="a-epoch"):
    return {
        "a": ComponentTransitionBinding(
            "a", 100, 70, 1, donor_epoch, EXACT, "a" * 64
        ),
        "b": ComponentTransitionBinding("b", 100, 120, 1, "b-epoch", EXACT),
    }


def _terminal(target, generation, *, converged=True):
    return {
        "terminal_status": "CONVERGED" if converged else "FAILED",
        "strong_terminal": converged,
        "requested_total_bytes": target,
        "applied_budget_generation": generation,
        "physical_state": {
            "desired_total_bytes": target,
            "applied_total_bytes": target,
            "in_shrink": False,
            "target_total_bytes": None,
            "used_bytes": target,
            "prealloc_bytes": 0,
            "mapped_resident_bytes": target,
        },
    }


class _Adapter:
    def __init__(self, *, donor_epoch="a-epoch", fail=None):
        self.bindings = _bindings(donor_epoch=donor_epoch)
        self.fail = fail
        self.calls = []

    def capture_transition_bindings(self, targets):
        assert targets == {"a": 70, "b": 120}
        return self.bindings

    def commit_budget(self, component, target, generation, decision_id):
        self.calls.append(("commit", component))
        return {"component": component, "target": target, "generation": generation}

    def wait_budget(self, component, command):
        self.calls.append(("wait", component))
        return _terminal(
            command["target"],
            command["generation"],
            converged=component != self.fail,
        )

    def read_existing_command(self, _component):
        return None

    def read_existing_terminal(self, _component):
        return None

    def observe_transition_terminal(self, component, **observation):
        self.calls.append(("observe", component, observation))


def test_compiler_emits_donor_first_component_opaque_transaction():
    transaction = compile_budget_transaction(_projection(), _bindings())

    assert [step.kind for step in transaction.steps] == [
        "REVALIDATE_ALL_SOURCES",
        "SHRINK_DONOR_TO_STRONG_TERMINAL",
        "CREDIT_ACTUAL_DONOR_RELEASES",
        "GROW_RECEIVER_FROM_CREDITED_BYTES",
        "COMMIT_GLOBAL_RESERVE",
    ]
    public = str(transaction.to_mapping())
    assert "private_groups" not in public
    assert "session" not in public


def test_compiler_rejects_unbalanced_pool_ledger():
    projection = replace(_projection(), allocation_ledger=(("a", "b", 20),))
    with pytest.raises(BudgetTransactionError, match="balance component"):
        compile_budget_transaction(projection, _bindings())


def test_executor_shrinks_before_growing_and_commits_reserve():
    adapter = _Adapter()
    result = execute_budget_transaction(
        compile_budget_transaction(_projection(), _bindings()),
        adapter=adapter,
        decision_id="decision",
    )

    assert result["terminal_status"] == "TRANSACTION_CONVERGED"
    assert [row for row in adapter.calls if row[0] == "commit"] == [
        ("commit", "a"),
        ("commit", "b"),
    ]
    observations = [row for row in adapter.calls if row[0] == "observe"]
    assert [row[1] for row in observations] == ["a", "b"]
    assert observations[0][2]["source_budget_bytes"] == 100
    assert observations[0][2]["target_budget_bytes"] == 70
    assert all(
        row[2]["finished_at_monotonic_ns"]
        >= row[2]["started_at_monotonic_ns"]
        for row in observations
    )
    assert all(
        terminal["transition_feedback_status"] == "OBSERVED"
        for terminal in result["component_terminals"]
    )
    assert result["committed_reserve_bytes"] == 10


def test_donor_failure_never_issues_receiver_command():
    adapter = _Adapter(fail="a")
    result = execute_budget_transaction(
        compile_budget_transaction(_projection(), _bindings()),
        adapter=adapter,
        decision_id="decision",
    )

    assert result["terminal_status"] == "DONOR_PHASE_FAILED"
    assert [row for row in adapter.calls if row[0] == "commit"] == [
        ("commit", "a")
    ]
    failed = result["component_terminals"][0]
    assert failed["terminal"]["terminal_status"] == "FAILED"
    assert (
        failed["finished_at_monotonic_ns"]
        >= failed["started_at_monotonic_ns"]
    )
    assert failed["elapsed_seconds"] >= 0.0


def test_donor_epoch_drift_requires_explicit_fresh_exact_rebinding():
    transaction = compile_budget_transaction(_projection(), _bindings())
    blocked = execute_budget_transaction(
        transaction,
        adapter=_Adapter(donor_epoch="new-epoch"),
        decision_id="blocked",
    )
    allowed = execute_budget_transaction(
        transaction,
        adapter=_Adapter(donor_epoch="new-epoch"),
        decision_id="allowed",
        refresh_donor_binding_on_epoch_drift=True,
    )

    assert blocked["terminal_status"] == "PRE_ACTUATION_FAILED"
    assert allowed["terminal_status"] == "TRANSACTION_CONVERGED"


def test_zero_budget_is_a_valid_component_terminal():
    projection = RuntimeBudgetProjection(
        candidate_id="atomic-swap",
        budgets=(("atomic", 0), ("interval", 100)),
        admitted=True,
        reason="ADMITTED",
        opportunities=(
            _opportunity("atomic", 100, 0),
            _opportunity("interval", 0, 100),
        ),
        allocation_ledger=(("atomic", "interval", 100),),
        pool_budget_bytes=100,
        current_reserve_bytes=0,
        candidate_reserve_bytes=0,
    )
    bindings = {
        "atomic": ComponentTransitionBinding(
            "atomic", 100, 0, 0, "atomic-epoch", EXACT, "a" * 64
        ),
        "interval": ComponentTransitionBinding(
            "interval", 0, 100, 0, "interval-epoch", EXACT
        ),
    }

    transaction = compile_budget_transaction(projection, bindings)
    assert dict(transaction.target_budgets)["atomic"] == 0
