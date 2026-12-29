from gmm.online.transaction import (
    EXACT,
    BudgetTransaction,
    ComponentTransitionBinding,
)
from gmm.online.runtime import (
    execute_journaled_runtime_transaction,
)
from gmm.online.pool import (
    ACTIVE,
    RECONCILIATION_REQUIRED,
    initialize_runtime_pool,
    read_runtime_pool,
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
        donor_action_certificates=(("child", "c" * 64),),
        allocation_ledger=(
            ("child", "parent", 20),
            ("child", "__reserve__", 10),
        ),
        steps=(),
        transaction_digest="d" * 64,
    )


def _initialize(path):
    initialize_runtime_pool(
        path,
        pool_id="gpu0",
        pool_budget_bytes=300,
        component_budgets={"child": 200, "parent": 100},
        reserve_bytes=0,
    )


class _Adapter:
    def __init__(self, *, drift=False, fail_donor=False):
        self.drift = drift
        self.fail_donor = fail_donor
        self.commits = []

    def capture_transition_bindings(self, targets):
        return {
            "child": ComponentTransitionBinding(
                "child", 200, targets["child"], 1,
                "drift" if self.drift else "child-state", EXACT, "c" * 64,
            ),
            "parent": ComponentTransitionBinding(
                "parent", 100, targets["parent"], 1, "parent-state", EXACT,
            ),
        }

    def commit_budget(self, component, target, generation, decision_id):
        self.commits.append(component)
        return {
            "component": component,
            "target": target,
            "generation": generation,
        }

    def wait_budget(self, component, command):
        converged = not (component == "child" and self.fail_donor)
        target = command["target"]
        return {
            "terminal_status": "CONVERGED" if converged else "FAILED",
            "strong_terminal": converged,
            "requested_total_bytes": target,
            "applied_budget_generation": command["generation"],
            "physical_state": {
                "desired_total_bytes": target,
                "applied_total_bytes": target,
                "in_shrink": False,
                "target_total_bytes": None,
                "used_bytes": target,
                "prealloc_bytes": 0,
            },
        }

    def read_existing_command(self, component):
        return None

    def read_existing_terminal(self, component):
        return None


def test_coordinator_commits_components_and_global_pool_as_one_transaction(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    adapter = _Adapter()

    result = execute_journaled_runtime_transaction(
        pool_journal_path=path,
        transaction=_transaction(),
        adapter=adapter,
        decision_id="decision-1",
    )

    assert adapter.commits == ["child", "parent"]
    assert result["prepared_pool_state"]["status"] == "PREPARED"
    assert result["component_terminal"]["terminal_status"] == "TRANSACTION_CONVERGED"
    assert result["resolved_pool_state"]["status"] == ACTIVE
    assert result["resolved_pool_state"]["component_budgets"] == {
        "child": 170,
        "parent": 120,
    }
    assert result["resolved_pool_state"]["reserve_bytes"] == 10


def test_pre_actuation_revalidation_failure_restores_active_source_pool(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    adapter = _Adapter(drift=True)

    result = execute_journaled_runtime_transaction(
        pool_journal_path=path,
        transaction=_transaction(),
        adapter=adapter,
        decision_id="decision-1",
    )

    assert adapter.commits == []
    assert result["component_terminal"]["terminal_status"] == "PRE_ACTUATION_FAILED"
    state = read_runtime_pool(path, require_active=True)
    assert state.status == ACTIVE
    assert dict(state.component_budgets) == {"child": 200, "parent": 100}


def test_unresolved_donor_command_forces_global_reconciliation(tmp_path):
    path = tmp_path / "pool.json"
    _initialize(path)
    adapter = _Adapter(fail_donor=True)

    result = execute_journaled_runtime_transaction(
        pool_journal_path=path,
        transaction=_transaction(),
        adapter=adapter,
        decision_id="decision-1",
    )

    assert adapter.commits == ["child"]
    assert result["component_terminal"]["terminal_status"] == "DONOR_PHASE_FAILED"
    state = read_runtime_pool(path)
    assert state.status == RECONCILIATION_REQUIRED
    assert state.component_budgets is None
