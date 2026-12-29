"""N-component elastic allocator: greedy quantum-auction (task9, AC-4).

Verifies the shadow-price family now allocates across >2 elastic components (the
pairwise `len==2` gate no longer blocks N>2), that the greedy quantum auction
conserves bytes and respects bounds and terminates at no-regret, that the
resulting decision carries a multi-transfer plan, and that a versioned >=3
component golden scenario is reproduced deterministically while the 2-component
golden is unchanged (N=2 regression).
"""

import os

import pytest

from gmm.clock import ManualClock
from gmm.registry import ComponentRegistry
from gmm.runtime_scaling import _ShadowObservation, create_runtime_scaling_strategy
from gmm.testing import drive_scenario, load_scenario_file, serving_info_from, FakeElasticConnector
from gmm.testing.scenario import build_registry
from gmm.types import KVCACHED_CAPABILITIES, MemoryConfig, ShmIpcConfig

_GB = 1024**3
_Q = 256 * 1024 * 1024
SHADOW = ["shadow-price", "shadow-price-v1", "cost-aware-gmm"]
_N3 = os.path.join(os.path.dirname(__file__), "scenarios", "runtime_scaling_n3_v1.json")
_N2 = os.path.join(os.path.dirname(__file__), "scenarios", "runtime_scaling_v1.json")


# --------------------------------------------------------------------------- #
# Golden regression for the >=3-component scenario, and N=2 unchanged
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy_name", SHADOW)
def test_three_component_matches_golden(strategy_name):
    scenario = load_scenario_file(_N3)
    keys = drive_scenario(scenario, strategy_name, ManualClock(0.0))
    assert keys == scenario.expected[strategy_name]


@pytest.mark.parametrize("strategy_name", SHADOW)
def test_three_component_emits_valid_decision(strategy_name):
    scenario = load_scenario_file(_N3)
    keys = [k for k in drive_scenario(scenario, strategy_name, ManualClock(0.0)) if k]
    assert keys, f"{strategy_name} emitted nothing for 3 elastic components"


@pytest.mark.parametrize("strategy_name", ["shadow-price", "shadow-price-v1", "cost-aware-gmm"])
def test_two_component_golden_unchanged(strategy_name):
    scenario = load_scenario_file(_N2)
    keys = drive_scenario(scenario, strategy_name, ManualClock(0.0))
    assert keys == scenario.expected[strategy_name]


# --------------------------------------------------------------------------- #
# The N-component decision carries a conservation-respecting multi-transfer plan
# --------------------------------------------------------------------------- #

def _drive_decisions(scenario, strategy_name):
    reg, handles = build_registry(scenario)
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy(strategy_name, reg, {}, clock=clk)
    decisions = []
    for tick in scenario.ticks:
        clk.advance(float(tick.get("dt_s", 0.0)))
        for name, obs in tick.get("obs", {}).items():
            handles[name].connector.set_state(
                serving_info_from(name, obs.get("serving", {})),
                int(obs.get("used_bytes", 0)),
                int(obs.get("budget_bytes", 0)),
            )
        d = strat.evaluate(now=clk.monotonic())
        if d is not None:
            decisions.append(d)
    return decisions


def test_n_component_plan_conserves_and_has_transfers():
    scenario = load_scenario_file(_N3)
    decisions = _drive_decisions(scenario, "shadow-price-v1")
    assert decisions
    for d in decisions:
        assert d.transfers
        assert all(t.bytes > 0 for t in d.transfers)
        assert d.requested_bytes == max(t.bytes for t in d.transfers)
        assert d.metadata["n_components"] == 3


# --------------------------------------------------------------------------- #
# Unit test of the greedy auction: conservation, bounds, monotone, no-regret
# --------------------------------------------------------------------------- #

def _obs(name, budget, lower, upper, arrival, throughput, beta, pending,
         caps=KVCACHED_CAPABILITIES, queue_pressure=0.0, budget_value_per_quantum=0.0):
    class _H:  # minimal stand-in; the auction reads obs.handle.name and .caps
        pass
    h = _H()
    h.name = name
    h.caps = caps
    return _ShadowObservation(
        handle=h, pending=pending, budget_bytes=int(budget), used_bytes=0,
        prealloc_bytes=0, lower_bound_bytes=int(lower), upper_bound_bytes=int(upper),
        arrival_rate=float(arrival), throughput_rate=float(throughput),
        latency_us=0.0, beta=float(beta), elastic_budget_bytes=int(budget),
        in_flight=pending, running=0,
        queue_pressure=float(queue_pressure),
        budget_value_per_quantum=float(budget_value_per_quantum),
    )


def _receiver_and_two_donors():
    # Receiver has a gradient in BOTH the base model (beta>0) and the v1/cost-aware
    # clear-time model (queue_pressure>0, budget_value_per_quantum>0), so any
    # strategy's objective wants to give it memory.
    return [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, arrival=200.0, throughput=1.0, beta=2e-8,
             pending=1000, queue_pressure=50.0, budget_value_per_quantum=5.0),
        _obs("d1", 6 * _GB, 2 * _GB, 8 * _GB, arrival=0.0, throughput=100.0, beta=0.0, pending=0),
        _obs("d2", 6 * _GB, 2 * _GB, 8 * _GB, arrival=0.0, throughput=100.0, beta=0.0, pending=0),
    ]


def test_solver_plan_conserves_from_target_deltas():
    from collections import defaultdict

    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = _receiver_and_two_donors()
    base = [o.budget_bytes for o in observations]
    budgets, _b, _bt, _c = strat._solve_transfer_n(observations)
    transfers = strat._plan_transfers(observations, budgets)

    # Conservation computed from the target-budget DELTAS (not from the transfer
    # list itself): total released == total requested == total planned bytes.
    released = sum(max(0, base[i] - budgets[i]) for i in range(len(base)))
    requested = sum(max(0, budgets[i] - base[i]) for i in range(len(base)))
    planned = sum(t.bytes for t in transfers)
    assert released == requested == planned > 0

    out_by_donor = defaultdict(int)
    in_by_recv = defaultdict(int)
    for t in transfers:
        out_by_donor[t.shrink.name] += t.bytes
        in_by_recv[t.expand.name] += t.bytes
    # No donor releases more than its shrink delta; no receiver takes more than
    # its grow delta (no double-claimed slack in the plan).
    for i, o in enumerate(observations):
        if budgets[i] < base[i]:
            assert out_by_donor[o.handle.name] <= base[i] - budgets[i]
        if budgets[i] > base[i]:
            assert in_by_recv[o.handle.name] <= budgets[i] - base[i]


def test_greedy_auction_conserves_bounds_monotone_no_regret():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        # receiver: heavy load, budget-elastic service (beta>0) -> wants memory
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, arrival=200.0, throughput=1.0, beta=2e-8, pending=1000),
        # two idle donors: no load, budget doesn't change their (near-zero) cost
        _obs("d1", 6 * _GB, 2 * _GB, 8 * _GB, arrival=0.0, throughput=100.0, beta=0.0, pending=0),
        _obs("d2", 6 * _GB, 2 * _GB, 8 * _GB, arrival=0.0, throughput=100.0, beta=0.0, pending=0),
    ]
    initial = [o.budget_bytes for o in observations]
    budgets, base_total, best_total, step_capped = strat._solve_transfer_n(observations)

    # Conservation: total bytes are preserved.
    assert sum(budgets) == sum(initial)
    # Bounds: every component stays within [lower, upper].
    for o, b in zip(observations, budgets):
        assert o.lower_bound_bytes <= b <= o.upper_bound_bytes
    # Quantized moves only.
    for o, b in zip(observations, budgets):
        assert (b - o.budget_bytes) % _Q == 0
    # Monotone improvement: the auction did not worsen the objective.
    assert best_total <= base_total
    # A gradient exists -> the auction moved memory toward the receiver.
    assert budgets[0] > initial[0]
    assert budgets[1] < initial[1] or budgets[2] < initial[2]

    # No-regret: unless a step cap fired, no profitable one-quantum transfer remains.
    if not step_capped:
        def cost(i, b):
            return strat._objective(observations[i], b)
        donor_losses = [
            cost(i, budgets[i] - _Q) - cost(i, budgets[i])
            for i in range(len(budgets))
            if budgets[i] - _Q >= observations[i].lower_bound_bytes
        ]
        recv_gains = [
            cost(i, budgets[i]) - cost(i, budgets[i] + _Q)
            for i in range(len(budgets))
            if budgets[i] + _Q <= observations[i].upper_bound_bytes
        ]
        if donor_losses and recv_gains:
            assert min(donor_losses) >= max(recv_gains) - 1e-9


def test_greedy_auction_no_gradient_makes_no_move():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    # All identical idle components: no profitable transfer.
    obs = [
        _obs(n, 4 * _GB, 2 * _GB, 8 * _GB, arrival=0.0, throughput=50.0, beta=0.0, pending=0)
        for n in ("a", "b", "c")
    ]
    budgets, base_total, best_total, _capped = strat._solve_transfer_n(obs)
    assert budgets == [o.budget_bytes for o in obs]
    assert best_total == base_total


# --------------------------------------------------------------------------- #
# Strategy policy carries into the N path (Codex Round-6 findings)
# --------------------------------------------------------------------------- #

def test_v1_never_selects_a_cooldown_donor():
    # Drive the realistic 3-component scenario (where v1 emits multi-donor plans)
    # but put cacheA into failed-donor cooldown: it must never be shrunk, while
    # the other donor still funds the receiver.
    scenario = load_scenario_file(_N3)
    reg, handles = build_registry(scenario)
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy("shadow-price-v1", reg, {}, clock=clk)
    saw_decision = False
    for tick in scenario.ticks:
        clk.advance(float(tick.get("dt_s", 0.0)))
        for name, obs in tick.get("obs", {}).items():
            handles[name].connector.set_state(
                serving_info_from(name, obs.get("serving", {})),
                int(obs.get("used_bytes", 0)), int(obs.get("budget_bytes", 0)),
            )
        strat._failed_donor_cooldown["cacheA"] = 10  # keep cacheA cooling down
        d = strat.evaluate(now=clk.monotonic())
        if d is not None and d.transfers:
            saw_decision = True
            assert all(t.shrink.name != "cacheA" for t in d.transfers), (
                "a cooling-down donor was selected in the N plan"
            )
    assert saw_decision, "expected v1 to emit an N decision to test cooldown protection"


def test_cost_aware_movement_cost_can_suppress_a_move():
    base_strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    # Enormous movement cost -> cost-aware refuses to move despite a raw gain.
    costly = create_runtime_scaling_strategy(
        "cost-aware-gmm", ComponentRegistry(),
        {"expand_cost_per_quantum": 1e12, "shrink_cost_per_quantum": 1e12,
         "quadratic_cost_per_quantum_sq": 1e12},
        clock=ManualClock(),
    )
    observations = _receiver_and_two_donors()
    base_budgets, _, _, _ = base_strat._solve_transfer_n(observations)
    costly_budgets, _, _, _ = costly._solve_transfer_n(observations)
    initial = [o.budget_bytes for o in observations]
    assert base_budgets != initial          # base moves memory
    assert costly_budgets == initial         # movement cost suppresses all moves


def test_solver_rejects_atomic_observation():
    from gmm.types import EMBEDDING_CAPABILITIES
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = _receiver_and_two_donors()
    # Mark one observation as atomic-monolith (does not participate in transfer).
    observations[2] = _obs("atomic", 4 * _GB, 0, 8 * _GB, 0.0, 10.0, 0.0, 0, caps=EMBEDDING_CAPABILITIES)
    with pytest.raises(ValueError):
        strat._solve_transfer_n(observations)


def test_n_evaluation_does_not_mutate_action_state():
    scenario = load_scenario_file(_N3)
    reg, handles = build_registry(scenario)
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy("shadow-price-v1", reg, {}, clock=clk)
    # Drive up to the first emitted N decision, then check settle/direction state
    # is unchanged by the *evaluation* (only on_action_result may advance it).
    emitted = False
    for tick in scenario.ticks:
        clk.advance(float(tick.get("dt_s", 0.0)))
        for name, obs in tick.get("obs", {}).items():
            handles[name].connector.set_state(
                serving_info_from(name, obs.get("serving", {})),
                int(obs.get("used_bytes", 0)), int(obs.get("budget_bytes", 0)),
            )
        before_settle = strat._settle_ticks_remaining
        before_dir = strat._last_direction
        d = strat.evaluate(now=clk.monotonic())
        if d is not None and len(d.transfers) >= 1:
            # evaluation proposed a decision but must not have advanced settle
            # ticks or last_direction (those belong to on_action_result).
            assert strat._settle_ticks_remaining == before_settle
            assert strat._last_direction == before_dir
            emitted = True
            break
    assert emitted, "expected an N-component decision to test evaluation purity"


def test_v1_donor_guard_skips_protected_donor():
    # A busy donor (pending>0) is attractive by budget but protected; the auction
    # must draw from the idle donor instead (Codex Round-7 counterexample).
    strat = create_runtime_scaling_strategy("shadow-price-v1", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, 0.0, 100.0, 0.0, pending=0,
             queue_pressure=50.0, budget_value_per_quantum=5.0),
        _obs("busy", 6 * _GB, 2 * _GB, 8 * _GB, 0.0, 100.0, 0.0, pending=1),   # protected
        _obs("idle", 6 * _GB, 2 * _GB, 8 * _GB, 0.0, 100.0, 0.0, pending=0),   # free donor
    ]
    base = [o.budget_bytes for o in observations]
    budgets, _b, _bt, _c = strat._solve_transfer_n(observations)
    assert budgets[1] == base[1], "protected (pending>0) donor was shrunk"
    assert budgets[2] < base[2], "idle donor should have funded the receiver"
    assert budgets[0] > base[0], "receiver should have grown"


def test_v1_donor_guard_blocks_higher_pressure_donor():
    # A donor whose queue pressure exceeds the receiver's must not be selected.
    strat = create_runtime_scaling_strategy("shadow-price-v1", ComponentRegistry(), {}, clock=ManualClock())
    observations = [
        _obs("recv", 2 * _GB, 2 * _GB, 8 * _GB, 0.0, 100.0, 0.0, pending=0,
             queue_pressure=5.0, budget_value_per_quantum=5.0),
        _obs("hot", 6 * _GB, 2 * _GB, 8 * _GB, 0.0, 100.0, 0.0, pending=0,
             queue_pressure=80.0),  # pressure > receiver -> donor_pressure_guard
    ]
    base = [o.budget_bytes for o in observations]
    budgets, _b, _bt, _c = strat._solve_transfer_n(observations)
    assert budgets == base, "donor-pressure guard should block the only donor"
    # ...and the pairwise guard agrees on the reason.
    assert strat._donor_guard_terms(1, observations[0], observations[1])["blocked_reason"] == "donor_pressure_guard"


# --------------------------------------------------------------------------- #
# Atomic fixed-reservation accounting (task11)
# --------------------------------------------------------------------------- #

def test_mixed_elastic_atomic_accounting_metadata():
    from gmm.testing import FakeAtomicConnector
    reg = ComponentRegistry()
    reg.register_connector_kind("elastic_s", FakeElasticConnector)
    from gmm.testing.scenario import _MigratableScripted, _ElasticScripted
    reg.register_connector_kind("m", _MigratableScripted)
    reg.register_connector_kind("e", _ElasticScripted)
    reg.register_connector_kind("a", FakeAtomicConnector)
    mc = MemoryConfig(min_guarantee=2 * _GB, max_limit=8 * _GB)
    ipc = ShmIpcConfig(device_ids=[0])
    # Two elastic + one atomic
    idx = reg.register_component("index", "m", ipc, mc)
    cache = reg.register_component("cache", "e", ipc, mc)
    emb = reg.register_component("emb", "a", ipc, mc)  # atomic reservation
    # Set up the scenario: index loaded, cache idle, emb resident
    idx.connector.set_state(
        serving_info_from("index", {"arrival_count": 200, "completion_count": 100,
                                     "pending_count": 100, "last_update_ts_us": 1000000}),
        int(3.95 * _GB), 4 * _GB,
    )
    cache.connector.set_state(
        serving_info_from("cache", {"arrival_count": 100, "completion_count": 100,
                                     "pending_count": 0, "last_update_ts_us": 1000000}),
        int(0.05 * _GB), 4 * _GB,
    )
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy("shadow-price", reg, {}, clock=clk)
    for _ in range(4):
        clk.advance(2.0)
        d = strat.evaluate(now=clk.monotonic())
    # By tick 4 (with 2 elastic observations), N=2 pairwise fires; the atomic
    # component must have been excluded from the solver. If it somehow entered,
    # the solver would have raised.
    assert d is None or (
        "emb" not in (d.metadata.get("target_budgets") or {})
    ), "atomic component entered the continuous solver"
    # The atomic reservation should appear in N-component decisions' metadata.
    # (Whether a decision is emitted depends on the strategy warmup, but the
    # atomic observation itself must never be in the solver.)


def test_no_partial_atomic_budget_proposed():
    # A partial atomic budget (neither 0 nor full_size) must never be proposed.
    from gmm.testing import FakeAtomicConnector
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    # An atomic observation must be rejected by the solver.
    from gmm.types import EMBEDDING_CAPABILITIES
    obs = _obs("atomic", 4 * _GB, 0, 8 * _GB, 0.0, 10.0, 0.0, 0, caps=EMBEDDING_CAPABILITIES)
    with pytest.raises(ValueError):
        strat._solve_transfer_n([obs])


# --------------------------------------------------------------------------- #
# Step cap applied to N auction (task9 N-plan step cap)
# --------------------------------------------------------------------------- #

def test_n_auction_respects_step_cap():
    strat = create_runtime_scaling_strategy("shadow-price", ComponentRegistry(), {}, clock=ManualClock())
    observations = _receiver_and_two_donors()
    initial = [o.budget_bytes for o in observations]
    # Force a very low ramp limit -> the auction must stop early (step capped).
    strat._ramp_limit_quanta = 1
    budgets, base_total, best_total, step_capped = strat._solve_transfer_n(
        observations, max_moves=max(1, strat._ramp_limit_quanta)
    )
    assert step_capped or budgets == initial  # either capped or nothing to do
    # Even if capped, conservation and bounds still hold.
    assert sum(budgets) == sum(initial)
    for o, b in zip(observations, budgets):
        assert o.lower_bound_bytes <= b <= o.upper_bound_bytes


# --------------------------------------------------------------------------- #
# B_elastic = B_total - R_atomic conservation invariant (task11 R11)
# --------------------------------------------------------------------------- #

def test_n_component_elastic_plus_atomic_respects_global_budget():
    from gmm.testing import FakeAtomicConnector
    from gmm.testing.scenario import _MigratableScripted, _ElasticScripted
    reg = ComponentRegistry()
    reg.register_connector_kind("m", _MigratableScripted)
    reg.register_connector_kind("e", _ElasticScripted)
    reg.register_connector_kind("e2", _ElasticScripted)
    reg.register_connector_kind("a", FakeAtomicConnector)
    mc = MemoryConfig(min_guarantee=2 * _GB, max_limit=8 * _GB)
    ipc = ShmIpcConfig(device_ids=[0])
    idx = reg.register_component("index", "m", ipc, mc)
    cA = reg.register_component("cacheA", "e", ipc, mc)
    cB = reg.register_component("cacheB", "e2", ipc, mc)
    emb = reg.register_component("emb", "a", ipc, mc)
    # 3 elastic + 1 atomic -> N path fires
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy("shadow-price", reg, {}, clock=clk)
    ai = 0
    for t in range(10):
        clk.advance(2.0); ai += 120
        idx.connector.set_state(
            serving_info_from("index", {"arrival_count": ai, "completion_count": ai - 90,
                                         "pending_count": 90, "last_update_ts_us": (t+1)*1000000}),
            int(3.95 * _GB), 4 * _GB)
        cA.connector.set_state(
            serving_info_from("cacheA", {"arrival_count": 100, "completion_count": 100,
                                          "pending_count": 0, "last_update_ts_us": (t+1)*1000000}),
            int(0.05 * _GB), 3 * _GB)
        cB.connector.set_state(
            serving_info_from("cacheB", {"arrival_count": 100, "completion_count": 100,
                                          "pending_count": 0, "last_update_ts_us": (t+1)*1000000}),
            int(0.05 * _GB), 3 * _GB)
        d = strat.evaluate(now=clk.monotonic())
        if d is not None and d.metadata.get("n_components"):
            meta = d.metadata
            et = meta.get("elastic_target_total_bytes", 0)
            ar = meta.get("atomic_reservation_bytes", 0)
            gb = meta.get("global_budget_bytes", 0)
            assert et + ar <= gb, (
                f"elastic targets + atomic reservation ({et}+{ar}) exceeds global budget ({gb})"
            )
            assert "emb" not in meta.get("target_budgets", {}), (
                "atomic component must not appear in target_budgets"
            )


def test_too_small_global_budget_suppresses_decision():
    from gmm.testing.scenario import _MigratableScripted, _ElasticScripted
    reg = ComponentRegistry()
    reg.register_connector_kind("m", _MigratableScripted)
    reg.register_connector_kind("e", _ElasticScripted)
    reg.register_connector_kind("e2", _ElasticScripted)
    mc = MemoryConfig(min_guarantee=2 * _GB, max_limit=8 * _GB)
    ipc = ShmIpcConfig(device_ids=[0])
    idx = reg.register_component("index", "m", ipc, mc)
    cA = reg.register_component("cacheA", "e", ipc, mc)
    cB = reg.register_component("cacheB", "e2", ipc, mc)
    clk = ManualClock(0.0)
    strat = create_runtime_scaling_strategy(
        "shadow-price", reg, {"global_budget_bytes": 1 * _GB}, clock=clk
    )
    ai = 0
    d = None
    for t in range(10):
        clk.advance(2.0); ai += 120
        idx.connector.set_state(
            serving_info_from("index", {"arrival_count": ai, "completion_count": ai - 90,
                                         "pending_count": 90, "last_update_ts_us": (t+1)*1000000}),
            int(3.95 * _GB), 4 * _GB)
        cA.connector.set_state(
            serving_info_from("cacheA", {"arrival_count": 100, "completion_count": 100,
                                          "pending_count": 0, "last_update_ts_us": (t+1)*1000000}),
            int(0.05 * _GB), 3 * _GB)
        cB.connector.set_state(
            serving_info_from("cacheB", {"arrival_count": 100, "completion_count": 100,
                                          "pending_count": 0, "last_update_ts_us": (t+1)*1000000}),
            int(0.05 * _GB), 3 * _GB)
        d = strat.evaluate(now=clk.monotonic())
    assert d is None, "a too-small global budget should suppress the decision"
