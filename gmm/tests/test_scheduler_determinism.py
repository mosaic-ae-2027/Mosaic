"""Deterministic scheduler tests: injectable clock, versioned golden scenarios,
and release-before-grow ordering.

Drives the four ported strategies from an on-disk, versioned, gmm-owned scenario
artifact and asserts their decisions match the recorded golden outputs; proves
determinism under a ``ManualClock``; exercises the executor's shrink -> release
-> grow ordering (and the not-released violation path); and verifies the
versioned scenario loader rejects unversioned/unknown-version traces at both the
in-memory and on-disk boundaries.
"""

import os

import pytest

from gmm.clock import ManualClock, SystemClock
from gmm.registry import ComponentRegistry
from gmm.runtime_scaling import (
    RuntimeScalingDecision,
    RuntimeScalingExecutor,
    RuntimeScalingService,
    create_runtime_scaling_strategy,
)
from gmm.testing import (
    SCENARIO_SCHEMA_VERSION,
    FakeElasticConnector,
    ScenarioVersionError,
    drive_scenario,
    load_scenario,
    load_scenario_file,
)
from gmm.types import MemoryConfig, ShmIpcConfig

_GB = 1024**3
STRATEGIES = ["gradual", "shadow-price", "shadow-price-v1", "cost-aware-gmm"]
_ARTIFACT = os.path.join(os.path.dirname(__file__), "scenarios", "runtime_scaling_v1.json")


def _scenario():
    return load_scenario_file(_ARTIFACT)


# --------------------------------------------------------------------------- #
# Golden regression: each strategy matches its recorded decision sequence
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("strategy_name", STRATEGIES)
def test_strategy_matches_golden_scenario(strategy_name):
    scenario = _scenario()
    keys = drive_scenario(scenario, strategy_name, ManualClock(0.0))
    assert keys == scenario.expected[strategy_name]


@pytest.mark.parametrize("strategy_name", STRATEGIES)
def test_every_strategy_emits_at_least_one_valid_decision(strategy_name):
    scenario = _scenario()
    keys = drive_scenario(scenario, strategy_name, ManualClock(0.0))
    emitted = [k for k in keys if k is not None]
    assert emitted, f"{strategy_name} emitted no decision under the golden scenario"
    # Bounds: requested bytes are positive and within [min, expand_ceiling] span.
    specs = {c.name: c for c in scenario.components}
    for key in emitted:
        _strategy, shrink, expand, requested, _direction = key
        assert shrink != expand
        span = specs[expand].max_limit - specs[expand].min_guarantee
        assert 0 < int(requested) <= span


@pytest.mark.parametrize("strategy_name", STRATEGIES)
def test_strategy_is_deterministic(strategy_name):
    scenario = _scenario()
    run_a = drive_scenario(scenario, strategy_name, ManualClock(0.0))
    run_b = drive_scenario(scenario, strategy_name, ManualClock(0.0))
    assert run_a == run_b


# --------------------------------------------------------------------------- #
# Release-before-grow ordering (executor)
# --------------------------------------------------------------------------- #

def _pair(donor_budget):
    reg = ComponentRegistry()
    reg.register_connector_kind("elastic_s", FakeElasticConnector)
    ipc = ShmIpcConfig(device_ids=[0])
    mc = MemoryConfig(min_guarantee=2 * _GB, max_limit=8 * _GB)
    donor = reg.register_component("donor", "elastic_s", ipc, mc)
    receiver = reg.register_component("receiver", "elastic_s", ipc, mc)
    donor.connector.set_memory_budget(int(donor_budget))  # above min_guarantee
    strat = create_runtime_scaling_strategy("shadow-price", reg, {}, clock=ManualClock(0.0))
    return donor, receiver, strat


def _decision(donor, receiver, req):
    return RuntimeScalingDecision(
        strategy="shadow-price",
        shrink_target=donor,
        expand_target=receiver,
        requested_bytes=int(req),
        direction="donor->receiver",
        reason="test",
        metadata={},
    )


def test_release_before_grow_success_records_shrink_then_expand():
    donor, receiver, strat = _pair(6 * _GB)
    recorded = []

    def applier(handle, budget):
        recorded.append((handle.name, int(budget)))
        handle.connector.set_memory_budget(int(budget))  # release is acknowledged
        return True

    executor = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    result = executor.execute(_decision(donor, receiver, _GB), strat)
    assert result.success and result.reason == "expand_success"
    # Shrink is applied BEFORE the expand (release-before-grow).
    assert recorded == [("donor", 5 * _GB), ("receiver", 3 * _GB)]


def test_expand_is_blocked_when_release_not_acknowledged():
    donor, receiver, strat = _pair(6 * _GB)
    recorded = []

    def applier(handle, budget):
        recorded.append((handle.name, int(budget)))  # does NOT release (no budget update)
        return True

    executor = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=applier,
        pending_shrink_processor=lambda: False,
        should_stop=lambda: True,  # bounded: don't spin waiting for a release
        clock=ManualClock(0.0),
    )
    result = executor.execute(_decision(donor, receiver, _GB), strat)
    assert not result.success
    assert result.reason == "actual_budget_not_released"
    assert [name for name, _ in recorded] == ["donor"]  # shrink attempted, NO expand


def test_expand_is_suppressed_when_shrink_pending():
    donor, receiver, strat = _pair(6 * _GB)
    recorded = []
    executor = RuntimeScalingExecutor(
        event_recorder=lambda e: None,
        budget_applier=lambda h, b: recorded.append((h.name, int(b))) or True,
        pending_shrink_processor=lambda: True,  # a prior capacity release is pending
        should_stop=lambda: False,
        clock=ManualClock(0.0),
    )
    result = executor.execute(_decision(donor, receiver, _GB), strat)
    assert result.reason == "pending_shrink"
    assert not result.success and not result.attempted
    assert recorded == []  # nothing applied while a release is pending


# --------------------------------------------------------------------------- #
# Service clock wiring (regression: _clock must be assigned)
# --------------------------------------------------------------------------- #

def test_service_tick_once_uses_clock_without_error():
    service = RuntimeScalingService(
        ComponentRegistry(),
        "gradual",
        {},
        event_recorder=lambda e: None,
        budget_applier=lambda h, b: True,
        clock=ManualClock(0.0),
    )
    # With no components the strategy yields None; the tick must still complete
    # (previously raised AttributeError because self._clock was unset).
    assert service.tick_once() is None


# --------------------------------------------------------------------------- #
# Versioned scenario loader: reject missing/unknown versions
# --------------------------------------------------------------------------- #

def test_scenario_file_loads_and_is_versioned():
    scenario = _scenario()
    assert scenario.schema_version == SCENARIO_SCHEMA_VERSION
    assert scenario.ticks and scenario.components


def test_loader_rejects_missing_version():
    with pytest.raises(ScenarioVersionError):
        load_scenario({"name": "no-version", "ticks": []})


def test_loader_rejects_unknown_version():
    with pytest.raises(ScenarioVersionError):
        load_scenario(
            {"schema_version": SCENARIO_SCHEMA_VERSION + 99, "name": "future", "ticks": []}
        )


def test_file_loader_rejects_unknown_version(tmp_path):
    import json

    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema_version": 999, "name": "x", "ticks": []}))
    with pytest.raises(ScenarioVersionError):
        load_scenario_file(str(bad))


# --------------------------------------------------------------------------- #
# Clock wiring sanity
# --------------------------------------------------------------------------- #

def test_strategies_use_injected_clock():
    clock = ManualClock(1234.0)
    for name in STRATEGIES:
        strat = create_runtime_scaling_strategy(name, ComponentRegistry(), {}, clock=clock)
        assert strat._now(None) == 1234.0
        assert strat._now(7.0) == 7.0


def test_default_clock_is_system_clock():
    strat = create_runtime_scaling_strategy("gradual", ComponentRegistry(), {})
    assert isinstance(strat._clock, SystemClock)
