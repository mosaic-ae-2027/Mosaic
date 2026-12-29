"""Shared fake-connector library + reusable conformance kit.

Validates that the conformance kit checks SHM MemInfo/ServingInfo field-contract
compliance (both the shared constants and each connector's declared layout) and
basic budget-bounds / release-acknowledgement behavior, runs against faiss,
kvcached, and the shared fake elastic + atomic connectors, and that connector
kinds can be enabled/disabled at the registry for ablation.
"""

from datetime import datetime

import pytest

from gmm.conformance import (
    check_connector_contract,
    check_connector_layout,
    check_shm_layout,
    connector_contract_problems,
    connector_layout_problems,
    shm_layout_problems,
)
from gmm.connectors import (
    EmbeddingModelConnector,
    FaissConnector,
    KVCachedConnector,
    LLMEngineConnector,
)
from gmm.exceptions import ConfigurationError
from gmm.registry import ComponentRegistry
from gmm.testing import FakeAtomicConnector, FakeElasticConnector
from gmm.types import (
    FAISS_CAPABILITIES,
    FAISS_MEM_INFO_FIELDS,
    KVCACHED_CAPABILITIES,
    MEM_INFO_FIELDS,
    SERVING_INFO_FIELDS,
    ComponentType,
    MemoryConfig,
    ShmStateField,
    ShmIpcConfig,
    capability_profile_problems,
)


def _mc():
    return MemoryConfig(min_guarantee=1024**3, max_limit=4 * 1024**3)


def _make(cls):
    conn = cls("c", ComponentType.CUSTOM, _mc(), ShmIpcConfig(device_ids=[0]))
    conn.initialize()
    return conn


# --------------------------------------------------------------------------- #
# SHM field-layout contract compliance (faiss + kvcached + serving)
# --------------------------------------------------------------------------- #

def test_meminfo_layouts_are_conformant():
    # kvcached uses the base 3-field MemInfo contract; faiss uses the superset.
    check_shm_layout("MEM_INFO", MEM_INFO_FIELDS, base_contract=MEM_INFO_FIELDS)
    check_shm_layout("FAISS_MEM_INFO", FAISS_MEM_INFO_FIELDS, base_contract=MEM_INFO_FIELDS)
    check_shm_layout("SERVING_INFO", SERVING_INFO_FIELDS)


def test_faiss_superset_matches_base_contract():
    # First three fields of the faiss superset must equal the base contract.
    assert FAISS_MEM_INFO_FIELDS[:3] == MEM_INFO_FIELDS
    assert not shm_layout_problems(FAISS_MEM_INFO_FIELDS, base_contract=MEM_INFO_FIELDS)


def test_overlapping_layout_is_rejected():
    bad = [
        ShmStateField("a", 0, 8, "int64"),
        ShmStateField("b", 4, 8, "int64"),  # overlaps a
    ]
    problems = shm_layout_problems(bad)
    assert any("overlap" in p for p in problems)


def test_layout_violating_base_contract_is_rejected():
    # A component that renames/moves a base field breaks the byte-contract.
    bad = [
        ShmStateField("total_size", 0, 4, "int32"),  # wrong size/dtype
        ShmStateField("used_size", 8, 8, "int64"),
        ShmStateField("prealloc_size", 16, 8, "int64"),
    ]
    with pytest.raises(Exception):
        check_shm_layout("BAD", bad, base_contract=MEM_INFO_FIELDS)


# --------------------------------------------------------------------------- #
# Declared-capability conformance (faiss + kvcached)
# --------------------------------------------------------------------------- #

def test_faiss_and_kvcached_capabilities_wellformed():
    assert capability_profile_problems(FAISS_CAPABILITIES) == []
    assert capability_profile_problems(KVCACHED_CAPABILITIES) == []


# --------------------------------------------------------------------------- #
# Behavioral kit against the shared fakes (budget-bounds / release-ack)
# --------------------------------------------------------------------------- #

def test_fake_elastic_passes_conformance_kit():
    conn = _make(FakeElasticConnector)
    check_connector_contract(conn, _mc())  # raises on failure


def test_fake_atomic_passes_conformance_kit():
    conn = _make(FakeAtomicConnector)
    check_connector_contract(conn, _mc())


def test_atomic_never_reports_partial_budget():
    conn = _make(FakeAtomicConnector)
    mc = _mc()
    with pytest.raises(ValueError, match="infeasible atomic budget"):
        conn.set_memory_budget((mc.min_guarantee + mc.max_limit) // 2)
    assert conn.get_current_budget() in (mc.min_guarantee, mc.max_limit)


def test_elastic_acknowledges_release():
    conn = _make(FakeElasticConnector)
    mc = _mc()
    conn.set_memory_budget(mc.max_limit)
    assert conn.get_current_budget() == mc.max_limit
    conn.set_memory_budget(mc.min_guarantee)
    assert conn.get_current_budget() == mc.min_guarantee


# --------------------------------------------------------------------------- #
# Negative: a connector that violates the SHM byte-contract fails the kit
# --------------------------------------------------------------------------- #

class _BadElasticConnector(FakeElasticConnector):
    """Silently drops below the min_guarantee floor -> violates budget-bounds."""

    def set_memory_budget(self, new_total_bytes):
        self._budget = int(new_total_bytes)  # no floor enforcement
        return True


def test_connector_violating_bounds_fails_kit():
    conn = _make(_BadElasticConnector)
    problems = connector_contract_problems(conn, _mc())
    assert any("min_guarantee" in p for p in problems)
    with pytest.raises(Exception):
        check_connector_contract(conn, _mc())


class _IgnoresReductions(FakeElasticConnector):
    """Accepts growth but ignores shrink -> fails release-acknowledgement."""

    def set_memory_budget(self, new_total_bytes):
        self._budget = max(self._budget, int(new_total_bytes))
        return True


def test_connector_ignoring_release_fails_kit():
    conn = _make(_IgnoresReductions)
    problems = connector_contract_problems(conn, _mc())
    assert any("acknowledg" in p for p in problems)
    with pytest.raises(Exception):
        check_connector_contract(conn, _mc())


# --------------------------------------------------------------------------- #
# Connector-level declared SHM layouts (faiss, kvcached, engines, fakes)
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize(
    "cls",
    [
        FaissConnector,
        KVCachedConnector,
        LLMEngineConnector,
        EmbeddingModelConnector,
        FakeElasticConnector,
        FakeAtomicConnector,
    ],
)
def test_connector_declares_conformant_layout(cls):
    # Class-level declaration is enough (no instantiation / hardware needed).
    assert connector_layout_problems(cls) == []
    check_connector_layout(cls)


def test_faiss_declares_meminfo_and_serving_layouts():
    assert FaissConnector.mem_info_layout == FAISS_MEM_INFO_FIELDS
    assert FaissConnector.serving_info_layout == SERVING_INFO_FIELDS
    assert KVCachedConnector.mem_info_layout == MEM_INFO_FIELDS


class _BadLayoutConnector(FakeElasticConnector):
    # Moves/renames a base MemInfo field -> breaks the byte-contract.
    mem_info_layout = [
        ShmStateField("total_size", 0, 4, "int32"),
        ShmStateField("used_size", 8, 8, "int64"),
        ShmStateField("prealloc_size", 16, 8, "int64"),
    ]


def test_malformed_connector_layout_is_rejected_at_registration():
    problems = connector_layout_problems(_BadLayoutConnector)
    assert any("mem_info" in p for p in problems)
    reg = ComponentRegistry()
    reg.register_connector_kind("bad_layout", _BadLayoutConnector)
    with pytest.raises(Exception):
        reg.register_component(
            "b", "bad_layout", ShmIpcConfig(device_ids=[0]), _mc()
        )


class _NoLayoutConnector(FakeElasticConnector):
    # Valid capabilities but omits the required MemInfo byte-contract entirely.
    mem_info_layout = None


def test_connector_without_meminfo_layout_is_rejected_at_registration():
    # A missing MemInfo layout must be reported, not silently accepted.
    problems = connector_layout_problems(_NoLayoutConnector)
    assert any("no MemInfo layout" in p for p in problems)
    reg = ComponentRegistry()
    reg.register_connector_kind("no_layout", _NoLayoutConnector)
    with pytest.raises(Exception):
        reg.register_component(
            "n", "no_layout", ShmIpcConfig(device_ids=[0]), _mc()
        )


# --------------------------------------------------------------------------- #
# Per-component ablation: enable/disable a connector KIND at the registry
# --------------------------------------------------------------------------- #

def test_per_component_kind_ablation():
    reg = ComponentRegistry()
    reg.register_connector_kind("fake_elastic", FakeElasticConnector)
    reg.register_connector_kind("fake_atomic", FakeAtomicConnector)
    ipc, mc = ShmIpcConfig(device_ids=[0]), _mc()

    # Disable the atomic kind: new atomic registration is rejected...
    reg.disable_connector_kind("fake_atomic")
    assert "fake_atomic" not in reg.list_connector_kinds()
    assert "fake_atomic" in reg.list_connector_kinds(include_disabled=True)
    with pytest.raises(ConfigurationError):
        reg.register_component("a", "fake_atomic", ipc, mc)
    # ...while the elastic kind still registers.
    reg.register_component("e", "fake_elastic", ipc, mc)
    assert {h.name for h in reg.list_components()} == {"e"}

    # Re-enable and register successfully.
    reg.enable_connector_kind("fake_atomic")
    reg.register_component("a", "fake_atomic", ipc, mc)
    assert {h.name for h in reg.list_components()} == {"e", "a"}
    check_connector_contract(reg.get("e").connector, mc)
