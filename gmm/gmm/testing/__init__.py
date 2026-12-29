"""Shared test helpers for gmm (fake connectors, scenario traces)."""

from .fakes import (
    FAKE_ATOMIC_CAPABILITIES,
    FAKE_ELASTIC_CAPABILITIES,
    FakeAtomicConnector,
    FakeElasticConnector,
)
from .scenario import (
    SCENARIO_SCHEMA_VERSION,
    ComponentSpec,
    Scenario,
    ScenarioVersionError,
    build_registry,
    drive_scenario,
    load_scenario,
    load_scenario_file,
    serving_info_from,
)

__all__ = [
    "FakeElasticConnector",
    "FakeAtomicConnector",
    "FAKE_ELASTIC_CAPABILITIES",
    "FAKE_ATOMIC_CAPABILITIES",
    "SCENARIO_SCHEMA_VERSION",
    "Scenario",
    "ComponentSpec",
    "ScenarioVersionError",
    "build_registry",
    "drive_scenario",
    "load_scenario",
    "load_scenario_file",
    "serving_info_from",
]
