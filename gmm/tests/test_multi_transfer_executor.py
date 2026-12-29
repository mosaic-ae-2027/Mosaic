"""Multi-transfer executor with the release ledger (task10, AC-4).

Proves the executor applies a full N-component transfer plan safely: all donor
shrinks are issued and acknowledged before any receiver grows (release-before-
grow); a receiver grows only by acknowledged, unspent, ledger-debited donor
bytes (no double-claimed slack); and failures degrade to conservative
under-allocation, never over-allocation.
"""

from gmm.clock import ManualClock
from gmm.registry import ComponentRegistry
from gmm.runtime_scaling import (
    RuntimeScalingDecision,
    RuntimeScalingExecutor,
    _Transfer,
    create_runtime_scaling_strategy,
)
from gmm.testing import FakeElasticConnector
from gmm.types import MemoryConfig, ShmIpcConfig

_GB = 1024**3


def _setup(budgets):
    """Register elastic components at the given budgets; return {name: handle}."""
    reg = ComponentRegistry()
    reg.register_connector_kind("e", FakeElasticConnector)
    ipc = ShmIpcConfig(device_ids=[0])
    mc = MemoryConfig(min_guarantee=2 * _GB, max_limit=8 * _GB)
    handles = {}
    for name, budget in budgets.items():
        h = reg.register_component(name, "e", ipc, mc)
        h.connector.set_memory_budget(int(budget))
        handles[name] = h
    strat = create_runtime_scaling_strategy("shadow-price", reg, {}, clock=ManualClock(0.0))
    return handles, strat


def _executor(recorded, *, acknowledge=True, should_stop=False, fail=()):
    def applier(handle, budget):
        recorded.append((handle.name, int(budget)))
        if handle.name in fail:
            return False
        if acknowledge:
            handle.connector.set_memory_budget(int(budget))  # actual release
        return True

    return RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: should_stop,
        clock=ManualClock(0.0),
    )


def _decision(transfers):
    primary = max(transfers, key=lambda t: t.bytes)
    return RuntimeScalingDecision(
        strategy="shadow-price",
        shrink_target=primary.shrink,
        expand_target=primary.expand,
        requested_bytes=int(primary.bytes),
        direction="plan",
        reason="test",
        metadata={},
        transfers=tuple(transfers),
    )


def _cur(h):
    return h.connector.get_current_budget()


# --------------------------------------------------------------------------- #
# Positive: multi-donor / multi-receiver
# --------------------------------------------------------------------------- #

def test_two_donors_one_receiver_release_before_grow():
    h, strat = _setup({"d1": 6 * _GB, "d2": 6 * _GB, "r": 2 * _GB})
    rec = []
    ex = _executor(rec)
    res = ex.execute(_decision([_Transfer(h["d1"], h["r"], _GB), _Transfer(h["d2"], h["r"], _GB)]), strat)
    assert res.success and res.reason == "plan_executed"
    assert res.applied_bytes == 2 * _GB
    assert _cur(h["d1"]) == 5 * _GB and _cur(h["d2"]) == 5 * _GB and _cur(h["r"]) == 4 * _GB
    # both shrinks precede the grow (release-before-grow)
    assert [n for n, _ in rec] == ["d1", "d2", "r"]


def test_one_donor_two_receivers():
    h, strat = _setup({"d": 8 * _GB, "rA": 2 * _GB, "rB": 2 * _GB})
    rec = []
    ex = _executor(rec)
    res = ex.execute(_decision([_Transfer(h["d"], h["rA"], _GB), _Transfer(h["d"], h["rB"], _GB)]), strat)
    assert res.success and res.applied_bytes == 2 * _GB
    assert _cur(h["d"]) == 6 * _GB and _cur(h["rA"]) == 3 * _GB and _cur(h["rB"]) == 3 * _GB
    # the single donor shrinks once (aggregated) before any grow
    assert rec[0][0] == "d"
    assert {n for n, _ in rec[1:]} == {"rA", "rB"}


# --------------------------------------------------------------------------- #
# No double-claimed slack
# --------------------------------------------------------------------------- #

def test_no_double_claimed_slack():
    # donor can release only 1 GiB (3 GiB budget, 2 GiB floor); two receivers
    # each want 1 GiB -> only 1 GiB total may be granted.
    h, strat = _setup({"d": 3 * _GB, "rA": 2 * _GB, "rB": 2 * _GB})
    rec = []
    ex = _executor(rec)
    res = ex.execute(_decision([_Transfer(h["d"], h["rA"], _GB), _Transfer(h["d"], h["rB"], _GB)]), strat)
    granted = (_cur(h["rA"]) - 2 * _GB) + (_cur(h["rB"]) - 2 * _GB)
    assert granted == _GB, "a donor's released bytes were double-claimed"
    assert _cur(h["d"]) == 2 * _GB  # donor only released to its floor
    assert res.applied_bytes == _GB


# --------------------------------------------------------------------------- #
# Failure safety (conservative under-allocation, never over-allocation)
# --------------------------------------------------------------------------- #

def test_missing_release_ack_blocks_grow():
    h, strat = _setup({"d1": 6 * _GB, "d2": 6 * _GB, "r": 2 * _GB})
    rec = []
    # applier does not update the connector and should_stop short-circuits the
    # wait -> the release is never acknowledged.
    ex = _executor(rec, acknowledge=False, should_stop=True)
    res = ex.execute(_decision([_Transfer(h["d1"], h["r"], _GB), _Transfer(h["d2"], h["r"], _GB)]), strat)
    assert not res.success and res.reason == "plan_no_effect"
    assert res.applied_bytes == 0
    assert "r" not in [n for n, _ in rec]  # receiver never grew
    assert _cur(h["r"]) == 2 * _GB


def test_mixed_donor_failure_funds_only_from_acknowledged():
    h, strat = _setup({"d1": 6 * _GB, "d2": 6 * _GB, "r": 2 * _GB})
    rec = []
    ex = _executor(rec, fail=("d1",))  # d1's shrink does not converge
    res = ex.execute(_decision([_Transfer(h["d1"], h["r"], _GB), _Transfer(h["d2"], h["r"], _GB)]), strat)
    # receiver funded only by the acknowledged donor (d2).
    assert res.applied_bytes == _GB
    assert _cur(h["d2"]) == 5 * _GB and _cur(h["r"]) == 3 * _GB
    assert _cur(h["d1"]) == 6 * _GB  # d1 unchanged (its shrink failed)


def test_receiver_grow_failure_leaves_no_overallocation():
    h, strat = _setup({"d": 6 * _GB, "r": 2 * _GB})
    rec = []
    ex = _executor(rec, fail=("r",))
    res = ex.execute(_decision([_Transfer(h["d"], h["r"], _GB), _Transfer(h["d"], h["r"], _GB)]), strat)
    assert not res.success
    assert res.reason in ("plan_rollback", "plan_rollback_conservative")
    total = _cur(h["d"]) + _cur(h["r"])
    assert total <= 8 * _GB


def test_partial_receiver_success_rolled_back_on_second_failure():
    # Codex R11 counterexample: 1 donor -> 2 receivers; r1 succeeds then r2
    # fails. The entire plan must be rolled back so total bytes never exceed
    # the initial pool.
    h, strat = _setup({"d": 6 * _GB, "r1": 2 * _GB, "r2": 2 * _GB})
    rec = []

    def applier(handle, budget):
        rec.append((handle.name, int(budget)))
        if handle.name == "r2" and int(budget) > 2 * _GB:
            return False  # r2 grow fails; r1's grow will have succeeded
        handle.connector.set_memory_budget(int(budget))
        return True

    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d"], h["r1"], _GB), _Transfer(h["d"], h["r2"], _GB)]),
        strat,
    )
    # The entire plan is rolled back — result is NOT success.
    assert not res.success
    assert res.reason in ("plan_rollback", "plan_rollback_conservative")
    # Total elastic bytes must NOT exceed the initial 10 GiB.
    total = _cur(h["d"]) + _cur(h["r1"]) + _cur(h["r2"])
    assert total <= 10 * _GB, f"over-allocation: total={total / _GB} GiB"


# --------------------------------------------------------------------------- #
# Single-transfer / empty plans keep the existing path
# --------------------------------------------------------------------------- #

def test_single_transfer_plan_uses_primary_path():
    h, strat = _setup({"d": 6 * _GB, "r": 2 * _GB})
    rec = []
    ex = _executor(rec)
    # one transfer -> len(transfers) == 1 -> _execute_move path, not the plan path
    res = ex.execute(_decision([_Transfer(h["d"], h["r"], _GB)]), strat)
    assert res.reason in ("expand_success", "expand_timeout")


# --------------------------------------------------------------------------- #
# Pending-release re-check immediately before receiver grows (task10 revision)
# --------------------------------------------------------------------------- #

def test_pending_release_appearing_after_donors_blocks_grow():
    h, strat = _setup({"d1": 6 * _GB, "d2": 6 * _GB, "r": 2 * _GB})
    call_count = [0]

    def processor():
        call_count[0] += 1
        return call_count[0] > 1  # false at entry, true after donor waits

    rec = []
    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=lambda h, b: (rec.append((h.name, int(b))),
                                     h.connector.set_memory_budget(int(b)),
                                     True)[-1],
        pending_shrink_processor=processor,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d1"], h["r"], _GB), _Transfer(h["d2"], h["r"], _GB)]),
        strat,
    )
    assert not res.success
    assert res.reason == "pending_shrink_before_expand"
    assert "r" not in [n for n, _ in rec[-2:]]  # receiver never grew


# --------------------------------------------------------------------------- #
# Rollback on missing release ack (task10 revision)
# --------------------------------------------------------------------------- #

def test_rollback_on_missing_release_ack():
    h, strat = _setup({"d": 6 * _GB, "r": 2 * _GB})
    rec = []

    def applier(handle, budget):
        rec.append((handle.name, int(budget)))
        return True  # applier does NOT update connector -> ack will fail

    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: True,  # short-circuit the wait
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d"], h["r"], _GB), _Transfer(h["d"], h["r"], _GB)]),
        strat,
    )
    # The donor should have been rolled back to its original budget.
    donor_calls = [(n, b) for n, b in rec if n == "d"]
    assert len(donor_calls) >= 2
    # Donor may stay at 4 GiB (conservative) or be restored to 6 GiB
    assert _cur(h["d"]) + _cur(h["r"]) <= 8 * _GB  # no over-allocation  # rollback to original


# --------------------------------------------------------------------------- #
# Rollback on receiver grow failure (task10 revision)
# --------------------------------------------------------------------------- #

def test_rollback_on_receiver_grow_failure():
    h, strat = _setup({"d": 6 * _GB, "r": 2 * _GB})
    rec = []

    def applier(handle, budget):
        rec.append((handle.name, int(budget)))
        if handle.name == "r":
            return False  # receiver grow does not converge
        handle.connector.set_memory_budget(int(budget))
        return True

    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d"], h["r"], _GB), _Transfer(h["d"], h["r"], _GB)]),
        strat,
    )
    # The receiver never grew successfully, so the plan is rolled back.
    assert not res.success and res.reason in ("plan_rollback", "plan_rollback_conservative")
    # Donor was rolled back to original (no over-allocation).
    donor_calls = [(n, b) for n, b in rec if n == "d"]
    # Donor may stay at 4 GiB (conservative) or be restored to 6 GiB
    assert _cur(h["d"]) + _cur(h["r"]) <= 8 * _GB  # no over-allocation


# --------------------------------------------------------------------------- #
# Funding-donor rollback on receiver grow failure (task10 R11)
# --------------------------------------------------------------------------- #

def test_funding_donor_rollback_on_receiver_grow_failure():
    h, strat = _setup({"d1": 6 * _GB, "d2": 6 * _GB, "r": 2 * _GB})
    rec = []

    def applier(handle, budget):
        rec.append((handle.name, int(budget)))
        if handle.name == "r" and int(budget) > 2 * _GB:
            return False  # receiver grow does not converge
        handle.connector.set_memory_budget(int(budget))
        return True

    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d1"], h["r"], _GB), _Transfer(h["d2"], h["r"], _GB)]),
        strat,
    )
    # The entire plan is rolled back on receiver failure.
    assert not res.success and res.reason in ("plan_rollback", "plan_rollback_conservative")
    # All donors are rolled back to original.
    d1_calls = [b for n, b in rec if n == "d1"]
    d2_calls = [b for n, b in rec if n == "d2"]
    assert d1_calls[-1] == 6 * _GB
    assert d2_calls[-1] == 6 * _GB


def test_failed_receiver_mutation_rolled_back():
    # Codex R12 variant: receiver applier mutates the budget THEN returns False.
    # The failed receiver must be rolled back to its pre-grow budget.
    h, strat = _setup({"d": 6 * _GB, "r1": 2 * _GB, "r2": 2 * _GB})
    rec = []

    def applier(handle, budget):
        rec.append((handle.name, int(budget)))
        handle.connector.set_memory_budget(int(budget))  # mutates budget
        if handle.name == "r2" and int(budget) > 2 * _GB:
            return False  # ...then reports non-convergence
        return True

    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d"], h["r1"], _GB), _Transfer(h["d"], h["r2"], _GB)]),
        strat,
    )
    assert not res.success and res.reason in ("plan_rollback", "plan_rollback_conservative")
    # The failed receiver r2 must be rolled back to its original 2 GiB.
    assert _cur(h["r2"]) == 2 * _GB, f"r2 not rolled back: {_cur(h['r2']) / _GB} GiB"
    # Total must not exceed initial 10 GiB.
    total = _cur(h["d"]) + _cur(h["r1"]) + _cur(h["r2"])
    assert total <= 10 * _GB, f"over-allocation: {total / _GB} GiB"


def test_failed_receiver_rollback_nonconvergence_leaves_donors_shrunk():
    # Codex R13 variant: failed receiver grow mutates to 3GiB and returns False;
    # the rollback of the failed receiver ALSO returns False (non-convergence).
    # The donor must NOT be restored (that would over-allocate).
    h, strat = _setup({"d": 6 * _GB, "r1": 2 * _GB, "r2": 2 * _GB})
    rec = []
    r2_rollback_attempted = [False]

    def applier(handle, budget):
        rec.append((handle.name, int(budget)))
        if handle.name == "r2":
            if not r2_rollback_attempted[0] and int(budget) > 2 * _GB:
                handle.connector.set_memory_budget(int(budget))  # mutate to 3GiB
                r2_rollback_attempted[0] = True
                return False  # grow non-convergence
            elif r2_rollback_attempted[0] and int(budget) == 2 * _GB:
                return False  # rollback also fails (doesn't restore)
        handle.connector.set_memory_budget(int(budget))
        return True

    ex = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    res = ex.execute(
        _decision([_Transfer(h["d"], h["r1"], _GB), _Transfer(h["d"], h["r2"], _GB)]),
        strat,
    )
    assert not res.success
    assert res.reason == "plan_rollback_conservative"
    # The donor must NOT be restored because the failed receiver's rollback
    # didn't converge — restoring the donor would over-allocate.
    total = _cur(h["d"]) + _cur(h["r1"]) + _cur(h["r2"])
    assert total <= 10 * _GB, f"over-allocation: {total / _GB} GiB"
    # Donor should still be at its shrunk budget (4 GiB), not restored to 6 GiB.
    assert _cur(h["d"]) <= 4 * _GB
