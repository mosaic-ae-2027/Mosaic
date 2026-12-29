"""Versioned, gmm-owned scenario traces for deterministic scheduler tests.

A scenario is a self-describing, versioned artifact: component specs, a sequence
of ticks (each a clock advance plus per-component scripted serving + memory
observations), and per-strategy expected decision keys (the gmm-owned golden
outputs). The loader rejects any trace that omits ``schema_version`` or declares
an unknown version — at both the in-memory and on-disk (file) boundaries — so a
trace can never be silently reinterpreted under an assumed layout.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Tuple

from ..clock import Clock, ManualClock
from ..connectors.base import ComponentConnector
from ..registry import ComponentRegistry
from ..types import (
    FAISS_CAPABILITIES,
    KVCACHED_CAPABILITIES,
    MEM_INFO_FIELDS,
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    MemoryConfig,
    MemoryInfo,
    ServingInfo,
    ShmIpcConfig,
)

# Bump when the on-disk scenario layout changes incompatibly.
SCENARIO_SCHEMA_VERSION = 1

# A decision key is the behavior-defining projection of a decision (or None).
DecisionKey = Optional[List[Any]]


class ScenarioVersionError(ValueError):
    """Raised when a scenario trace has a missing/unknown schema version."""


@dataclass(frozen=True)
class ComponentSpec:
    """How to register one component for a scenario run."""

    name: str
    role: str  # "migratable" (index-like) or "elastic" (cache-like)
    min_guarantee: int
    max_limit: int


@dataclass(frozen=True)
class Scenario:
    """A named, versioned scenario owned by gmm."""

    schema_version: int
    name: str
    components: Tuple[ComponentSpec, ...]
    ticks: Tuple[Dict[str, Any], ...]
    expected: Dict[str, List[DecisionKey]]


def _require_version(data: Mapping[str, Any]) -> None:
    if "schema_version" not in data:
        raise ScenarioVersionError(
            "scenario is missing the required 'schema_version' field"
        )
    version = data["schema_version"]
    if version != SCENARIO_SCHEMA_VERSION:
        raise ScenarioVersionError(
            f"unsupported scenario schema_version {version!r} "
            f"(this build supports {SCENARIO_SCHEMA_VERSION})"
        )


def load_scenario(data: Mapping[str, Any]) -> Scenario:
    """Parse a mapping into a :class:`Scenario`, enforcing the schema version."""
    if not isinstance(data, Mapping):
        raise TypeError(f"scenario must be a mapping, got {type(data).__name__}")
    _require_version(data)
    components = tuple(
        ComponentSpec(
            name=str(c["name"]),
            role=str(c.get("role", "elastic")),
            min_guarantee=int(c["min_guarantee"]),
            max_limit=int(c["max_limit"]),
        )
        for c in data.get("components", [])
    )
    ticks = tuple(dict(t) for t in data.get("ticks", []))
    expected = {
        str(k): list(v) for k, v in dict(data.get("expected", {})).items()
    }
    return Scenario(
        schema_version=SCENARIO_SCHEMA_VERSION,
        name=str(data.get("name", "scenario")),
        components=components,
        ticks=ticks,
        expected=expected,
    )


def load_scenario_file(path: str) -> Scenario:
    """Load a scenario from an on-disk JSON artifact, enforcing the version."""
    with open(path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, Mapping):
        raise TypeError("scenario file must contain a JSON object")
    return load_scenario(data)


def serving_info_from(name: str, fields: Mapping[str, int]) -> ServingInfo:
    """Build a ServingInfo from scripted fields (active by default)."""
    data = dict(fields)
    data.setdefault("serving_enabled", 1)
    data.setdefault("last_update_ts_us", 1)
    return ServingInfo(component_name=name, **data)


class _ScriptedConnector(ComponentConnector):
    """In-process elastic connector whose serving + memory are set per tick."""

    profile: CapabilityProfile = KVCACHED_CAPABILITIES
    mem_info_layout = MEM_INFO_FIELDS

    def __init__(self, component_name, component_type, memory_config, ipc_config):
        super().__init__(component_name, component_type, memory_config, ipc_config)
        self._budget = int(memory_config.min_guarantee)
        self._used = 0
        self._serving = ServingInfo(component_name=component_name)

    @property
    def capabilities(self) -> CapabilityProfile:
        return self.profile

    def set_state(self, serving: ServingInfo, used_bytes: int, budget_bytes: int) -> None:
        self._serving = serving
        self._used = int(used_bytes)
        self._budget = int(budget_bytes)

    def initialize(self):
        self._initialized = True

    def shutdown(self):
        self._initialized = False

    def get_status(self):
        return ComponentStatus(
            name=self._component_name,
            component_type=self._component_type,
            state="healthy",
            last_heartbeat=datetime.now(),
            memory_used_bytes=self._used,
            memory_total_bytes=self._budget,
        )

    def get_memory_stats(self):
        return MemoryInfo(
            total_bytes=self._budget, used_bytes=self._used, prealloc_bytes=0,
            timestamp=datetime.now(),
        )

    def get_current_budget(self):
        return self._budget

    def get_serving_info(self):
        return self._serving

    def set_memory_budget(self, new_total_bytes):
        self._budget = int(new_total_bytes)
        return True


class _MigratableScripted(_ScriptedConnector):
    profile = FAISS_CAPABILITIES


class _ElasticScripted(_ScriptedConnector):
    profile = KVCACHED_CAPABILITIES


_ROLE_KINDS = {"migratable": _MigratableScripted, "elastic": _ElasticScripted}


def _decision_key(decision) -> DecisionKey:
    if decision is None:
        return None
    return [
        decision.strategy,
        decision.shrink_target.name,
        decision.expand_target.name,
        int(decision.requested_bytes),
        decision.direction,
    ]


def build_registry(scenario: Scenario) -> Tuple[ComponentRegistry, Dict[str, Any]]:
    """Register a scripted connector per component spec; return handles by name."""
    from ..runtime_scaling import ComponentHandle  # noqa: F401 (type only)

    reg = ComponentRegistry()
    handles: Dict[str, Any] = {}
    for spec in scenario.components:
        kind = f"_scenario_{spec.role}"
        reg.register_connector_kind(kind, _ROLE_KINDS[spec.role])
        handle = reg.register_component(
            spec.name,
            kind,
            ShmIpcConfig(device_ids=[0]),
            MemoryConfig(min_guarantee=spec.min_guarantee, max_limit=spec.max_limit),
        )
        handles[spec.name] = handle
    return reg, handles


def drive_scenario(
    scenario: Scenario,
    strategy_name: str,
    clock: Optional[Clock] = None,
) -> List[DecisionKey]:
    """Drive ``strategy_name`` through ``scenario`` and return decision keys.

    Deterministic: identical scenario + strategy yields identical keys.
    """
    from ..runtime_scaling import create_runtime_scaling_strategy

    clk = clock or ManualClock(0.0)
    reg, handles = build_registry(scenario)
    strat = create_runtime_scaling_strategy(strategy_name, reg, {}, clock=clk)
    keys: List[DecisionKey] = []
    for tick in scenario.ticks:
        clk.advance(float(tick.get("dt_s", 0.0)))
        for name, obs in tick.get("obs", {}).items():
            serving = serving_info_from(name, obs.get("serving", {}))
            handles[name].connector.set_state(
                serving, int(obs.get("used_bytes", 0)), int(obs.get("budget_bytes", 0))
            )
        keys.append(_decision_key(strat.evaluate(now=clk.monotonic())))
    return keys
