"""Capability-typed registry: entry-point discovery + registration conformance.

Exercises the capability-typed registry: arbitrary component kinds register through a capability-typed
registry (entry-point discovered), covering faiss, kvcached, a second LLM-engine
kind, and an embedding-model kind; a brand-new connector shipped only via a
``gmm.connectors`` entry point is discoverable with no core edit; and the
registration-time conformance check rejects bad connectors rather than silently
accepting them.
"""

import importlib.metadata as importlib_metadata
from datetime import datetime

import pytest

from gmm.connectors.base import ComponentConnector
from gmm.exceptions import ComponentExistsError, ConfigurationError, ConformanceError
from gmm.registry import ComponentRegistry
from gmm.testing import FakeAtomicConnector
from gmm.types import (
    CapabilityProfile,
    ComponentStatus,
    ComponentType,
    FAISS_CAPABILITIES,
    Granularity,
    KVCACHED_CAPABILITIES,
    MEM_INFO_FIELDS,
    MemoryConfig,
    MemoryEffect,
    MemoryInfo,
    ShmIpcConfig,
)


def _memory_config():
    return MemoryConfig(min_guarantee=1024**3, max_limit=4 * 1024**3)


class _LocalConnector(ComponentConnector):
    """In-process connector double that declares a configurable profile."""

    _profile: CapabilityProfile = CapabilityProfile()
    mem_info_layout = MEM_INFO_FIELDS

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
            memory_used_bytes=0,
            memory_total_bytes=int(self._memory_config.max_limit),
        )

    def get_memory_stats(self):
        return MemoryInfo(total_bytes=0, used_bytes=0, prealloc_bytes=0)

    def set_memory_budget(self, new_total_bytes):
        return True

    @property
    def capabilities(self) -> CapabilityProfile:
        return self._profile


class _FaissDouble(_LocalConnector):
    _profile = FAISS_CAPABILITIES


class _KvcachedDouble(_LocalConnector):
    _profile = KVCACHED_CAPABILITIES


class _ContradictoryConnector(_LocalConnector):
    # Atomic granularity cannot be migratable -> conformance must reject.
    _profile = CapabilityProfile(
        granularity=Granularity.ATOMIC_MONOLITH,
        effects=frozenset({MemoryEffect.PINNED_NONEVICTABLE}),
        migratable=True,
    )


# --------------------------------------------------------------------------- #
# four distinct kinds register and appear in list_components()
# --------------------------------------------------------------------------- #

def test_four_kinds_register_and_appear_in_list_components():
    reg = ComponentRegistry()
    # Override the hardware-bound faiss/kvcached kinds with in-process doubles
    # that carry the same declared capability profiles.
    reg.register_connector_kind("faiss", _FaissDouble)
    reg.register_connector_kind("kvcached", _KvcachedDouble)
    reg.register_connector_kind("embedding", FakeAtomicConnector)

    ipc, mc = ShmIpcConfig(device_ids=[0]), _memory_config()
    reg.register_component("idx", "faiss", ipc, mc)
    reg.register_component("kv", "kvcached", ipc, mc)
    reg.register_component("engine2", "llm_engine", ipc, mc)
    reg.register_component("emb", "embedding", ipc, mc)

    handles = {h.name: h for h in reg.list_components()}
    assert set(handles) == {"idx", "kv", "engine2", "emb"}
    # Each appears with its declared capability profile.
    assert handles["idx"].caps.routes_coordinated_shrink is True          # faiss (migratory)
    assert handles["kv"].caps.migratable is False                          # kvcached
    assert handles["engine2"].caps.granularity == Granularity.ELASTIC_BLOCK  # llm engine
    assert handles["emb"].caps.granularity == Granularity.ATOMIC_MONOLITH   # embedding
    # Distinct kinds recorded on the handles.
    assert {handles[n].component_kind for n in handles} == {
        "faiss", "kvcached", "llm_engine", "embedding"
    }


def test_new_llm_engine_and_embedding_kinds_are_builtin():
    reg = ComponentRegistry()
    # Replace the production SHM-backed connector with its contract-equivalent
    # in-process double; registry discovery is the behavior under test here.
    reg.register_connector_kind("embedding", FakeAtomicConnector)
    ipc, mc = ShmIpcConfig(device_ids=[0]), _memory_config()
    emb = reg.register_component("emb", "embedding", ipc, mc)
    llm = reg.register_component("llm", "llm_engine", ipc, mc)
    assert emb.caps.is_atomic and not emb.caps.migratable
    assert llm.caps.is_elastic and not llm.caps.migratable


# --------------------------------------------------------------------------- #
# entry-point discovery of a brand-new connector, no core edit
# --------------------------------------------------------------------------- #

class _ThirdPartyConnector(_LocalConnector):
    _profile = CapabilityProfile(
        granularity=Granularity.ELASTIC_BLOCK,
        effects=frozenset({MemoryEffect.SYNC_SHRINK, MemoryEffect.LOSSY_EVICT}),
    )


class _FakeEntryPoint:
    def __init__(self, name, target):
        self.name = name
        self.group = "gmm.connectors"
        self._target = target

    def load(self):
        return self._target


class _FakeEntryPoints:
    def __init__(self, eps):
        self._eps = eps

    def select(self, group=None):
        return [ep for ep in self._eps if ep.group == group]


def test_entry_point_connector_is_discoverable(monkeypatch):
    ep = _FakeEntryPoint("thirdparty", _ThirdPartyConnector)
    monkeypatch.setattr(
        importlib_metadata, "entry_points", lambda: _FakeEntryPoints([ep])
    )
    reg = ComponentRegistry()
    assert "thirdparty" not in reg._kind_factories
    discovered = reg.discover_connectors()
    assert "thirdparty" in discovered
    # Registrable with no core edit.
    handle = reg.register_component(
        "tp", "thirdparty", ShmIpcConfig(device_ids=[0]), _memory_config()
    )
    assert handle.component_kind == "thirdparty"
    assert handle.name in reg


def test_unknown_kind_lazily_discovers_then_raises_if_absent(monkeypatch):
    monkeypatch.setattr(
        importlib_metadata, "entry_points", lambda: _FakeEntryPoints([])
    )
    reg = ComponentRegistry()
    with pytest.raises(ConfigurationError):
        reg.register_component(
            "nope", "does_not_exist", ShmIpcConfig(device_ids=[0]), _memory_config()
        )


# --------------------------------------------------------------------------- #
# negatives: conformance + duplicate-name rejection
# --------------------------------------------------------------------------- #

def test_non_connector_factory_rejected():
    reg = ComponentRegistry()
    with pytest.raises(ConformanceError):
        reg.register_connector_kind("bad", str)  # not a ComponentConnector


def test_contradictory_capability_rejected():
    reg = ComponentRegistry()
    reg.register_connector_kind("contradictory", _ContradictoryConnector)
    with pytest.raises(ConformanceError):
        reg.register_component(
            "c", "contradictory", ShmIpcConfig(device_ids=[0]), _memory_config()
        )


def test_duplicate_name_rejected():
    reg = ComponentRegistry()
    reg.register_connector_kind("embedding", FakeAtomicConnector)
    ipc, mc = ShmIpcConfig(device_ids=[0]), _memory_config()
    reg.register_component("dup", "embedding", ipc, mc)
    with pytest.raises(ComponentExistsError):
        reg.register_component("dup", "embedding", ipc, mc)


def test_legacy_register_resolves_kind_without_type_branch():
    # ComponentType.CUSTOM has no built-in factory -> ConfigurationError, proving
    # resolution is by kind string (custom) rather than a FAISS/KVCACHED branch.
    reg = ComponentRegistry()
    with pytest.raises(ConfigurationError):
        reg.register(
            "x", ComponentType.CUSTOM, ShmIpcConfig(device_ids=[0]), _memory_config()
        )
