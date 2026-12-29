"""Capability-typed policy dispatch tests.

Verifies that memory-management policy in gmm is dispatched from
``CapabilityProfile`` traits rather than from a component-type identity:

- faiss and kvcached are expressed purely as capability profiles;
- the orchestrator routes the coordinated (plan->evict->migrate) shrink path by
  the declared migratory-shrink *effect*, and swapping a component's declared
  effects changes the path taken with no change to its type identity;
- a component that does not declare the migratory effect never enters the
  coordinated/migration path;
- no policy branch in the scheduler/orchestrator modules keys on a
  component-type-name equality.
"""

import os
import re
from datetime import datetime

import pytest

from gmm.memory.orchestrator import MemoryOrchestrator
from gmm.registry import ComponentHandle, ComponentRegistry
from gmm.types import (
    BottleneckClass,
    CapabilityProfile,
    ComponentType,
    FAISS_CAPABILITIES,
    Granularity,
    KVCACHED_CAPABILITIES,
    MemoryConfig,
    MemoryEffect,
    ShmIpcConfig,
    default_capabilities_for,
)


class _StubConnector:
    """Minimal connector stub; the dispatch tests never touch its methods."""

    def __init__(self, budget: int = 1000):
        self._budget = budget

    def get_current_budget(self) -> int:
        return self._budget


def _make_handle(caps: CapabilityProfile, component_type=ComponentType.CUSTOM) -> ComponentHandle:
    return ComponentHandle(
        name="c",
        component_type=component_type,
        connector=_StubConnector(),
        memory_config=MemoryConfig(min_guarantee=0, max_limit=10_000),
        ipc_config=ShmIpcConfig(device_ids=[0]),
        registered_at=datetime.now(),
        metadata={},
        capabilities=caps,
    )


# --------------------------------------------------------------------------- #
# Reference profiles
# --------------------------------------------------------------------------- #

def test_faiss_profile_is_elastic_migratory():
    caps = FAISS_CAPABILITIES
    assert caps.granularity == Granularity.ELASTIC_BLOCK
    assert caps.has_effect(MemoryEffect.MIGRATORY_SHRINK)
    assert caps.has_effect(MemoryEffect.LOSSY_EVICT)
    assert caps.migratable is True
    assert caps.routes_coordinated_shrink is True
    assert caps.uses_per_device_budget is True
    assert caps.bottleneck_class == BottleneckClass.GPU_MEM


def test_kvcached_profile_is_elastic_synchronous_nonmigratable():
    caps = KVCACHED_CAPABILITIES
    assert caps.granularity == Granularity.ELASTIC_BLOCK
    assert caps.has_effect(MemoryEffect.SYNC_SHRINK)
    assert caps.has_effect(MemoryEffect.LOSSY_EVICT)
    assert caps.migratable is False
    assert caps.routes_coordinated_shrink is False
    assert caps.uses_per_device_budget is False
    # Declared reserve obligations (kvcached-style burst headroom).
    assert caps.receiver_reserve is True
    assert caps.donor_reserve is True


def test_default_capability_for_unknown_type():
    caps = default_capabilities_for(ComponentType.CUSTOM)
    assert caps.granularity == Granularity.ELASTIC_BLOCK
    assert caps.migratable is False
    assert caps.routes_coordinated_shrink is False


# --------------------------------------------------------------------------- #
# Orchestrator shrink-path dispatch by declared effects
# --------------------------------------------------------------------------- #

def _instrument(orch: MemoryOrchestrator, old_budget: int):
    calls = []
    orch._coordinated_shrink_faiss = (  # type: ignore[assignment]
        lambda handle, name, target, record_events=True: calls.append("coordinated") or True
    )
    orch._direct_set_budget = (  # type: ignore[assignment]
        lambda handle, name, target, record_events=True: calls.append("direct") or True
    )
    orch._desired_budget_for_apply_decision = lambda handle: old_budget  # type: ignore[assignment]
    return calls


def test_migratory_effect_routes_coordinated_shrink():
    orch = MemoryOrchestrator(ComponentRegistry())
    calls = _instrument(orch, old_budget=1000)
    handle = _make_handle(
        CapabilityProfile(
            granularity=Granularity.ELASTIC_BLOCK,
            effects=frozenset({MemoryEffect.MIGRATORY_SHRINK, MemoryEffect.LOSSY_EVICT}),
            migratable=True,
        )
    )
    orch._apply_target(handle, "c", 500)  # target < old_budget -> shrink
    assert calls == ["coordinated"]


def test_swapping_effects_changes_shrink_path_without_type_change():
    # Same component_type identity for both handles; only the declared effects
    # differ, and that alone must change the dispatched path.
    identity = ComponentType.FAISS

    orch = MemoryOrchestrator(ComponentRegistry())
    calls = _instrument(orch, old_budget=1000)
    migratory = _make_handle(
        CapabilityProfile(
            effects=frozenset({MemoryEffect.MIGRATORY_SHRINK, MemoryEffect.LOSSY_EVICT}),
            migratable=True,
        ),
        component_type=identity,
    )
    orch._apply_target(migratory, "c", 500)
    assert calls == ["coordinated"]

    calls.clear()
    synchronous = _make_handle(
        CapabilityProfile(
            effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
            migratable=False,
        ),
        component_type=identity,  # identical type identity
    )
    orch._apply_target(synchronous, "c", 500)
    assert calls == ["direct"]


def test_nonmigratory_never_enters_coordinated_path_even_on_shrink():
    orch = MemoryOrchestrator(ComponentRegistry())
    calls = _instrument(orch, old_budget=1000)
    handle = _make_handle(KVCACHED_CAPABILITIES)
    orch._apply_target(handle, "c", 100)  # aggressive shrink
    assert calls == ["direct"]


def test_expand_never_routes_coordinated():
    orch = MemoryOrchestrator(ComponentRegistry())
    calls = _instrument(orch, old_budget=1000)
    handle = _make_handle(FAISS_CAPABILITIES)
    orch._apply_target(handle, "c", 1500)  # target > old_budget -> expand
    assert calls == ["direct"]


# --------------------------------------------------------------------------- #
# Static check: no component-type-name policy branch in scheduler modules
# --------------------------------------------------------------------------- #

def test_no_component_type_policy_branch_in_policy_modules():
    import gmm

    pkg_dir = os.path.dirname(os.path.abspath(gmm.__file__))
    policy_modules = [
        os.path.join(pkg_dir, "runtime_scaling.py"),
        os.path.join(pkg_dir, "manager.py"),
        os.path.join(pkg_dir, "memory", "orchestrator.py"),
        os.path.join(pkg_dir, "memory", "shrink_planner.py"),
        os.path.join(pkg_dir, "policy", "strategies.py"),
        os.path.join(pkg_dir, "policy", "engine.py"),
    ]
    pattern = re.compile(
        r"component_type\s*==\s*ComponentType\.(FAISS|KVCACHED)"
        r"|ComponentType\.(FAISS|KVCACHED)\s*==\s*"
    )
    offenders = []
    for path in policy_modules:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            for lineno, line in enumerate(fh, 1):
                if pattern.search(line):
                    offenders.append(f"{os.path.basename(path)}:{lineno}: {line.strip()}")
    assert not offenders, "Type-name policy branches found:\n" + "\n".join(offenders)
