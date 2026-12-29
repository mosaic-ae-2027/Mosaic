import os
import types
import uuid

import posix_ipc
import pytest

from kvcached.cli.utils import (
    MemInfoStruct,
    RwLockedShm,
    get_ipc_path,
    init_kv_cache_limit,
)
from kvcached.integration.sglang.ame_budget_terminal import (
    AMEBudgetTerminalError,
    ComponentBudgetTerminalJournal,
    budget_protocol_paths,
    commit_budget_command,
    commit_reclaim_intent,
    observe_component_reclaim_intent,
    read_reclaim_intent,
    read_budget_terminal,
)
from kvcached.integration.sglang.session_admission_controller import (
    _gpu_capacity_tokens,
    admission_reclaim_intent,
)


class FakePageAllocator:
    page_size = 100

    def __init__(self, ipc_name):
        self.mem_info_tracker = types.SimpleNamespace(ipc_name=ipc_name)


class FakeAllocator:
    num_layers = 2
    num_kv_buffers = 2
    block_mem_size = 10

    def __init__(self, ipc_name):
        self.page_allocator = FakePageAllocator(ipc_name)
        self.mem_size = 100
        self.in_shrink = False
        self.target_num_blocks = None
        self.mapped = 0
        self.blocks = 0

    def get_mapped_memory_size(self):
        return self.mapped

    def _get_num_alloced_blocks(self):
        return self.blocks


@pytest.fixture
def protocol(tmp_path, monkeypatch):
    ipc_name = f"ame_budget_test_{uuid.uuid4().hex}"
    component_id = "llm:qwen3-4b:kv:test"
    monkeypatch.setenv("KVCACHED_AME_BUDGET_JOURNAL_DIR", str(tmp_path))
    init_kv_cache_limit(ipc_name, 400)
    try:
        yield ipc_name, component_id
    finally:
        try:
            posix_ipc.unlink_shared_memory(ipc_name)
        except Exception:
            pass
        try:
            os.unlink(get_ipc_path(ipc_name))
        except FileNotFoundError:
            pass


def _set_usage(ipc_name, used, prealloc):
    with RwLockedShm(
        ipc_name, MemInfoStruct.SHM_SIZE, RwLockedShm.WLOCK
    ) as mm:
        state = MemInfoStruct.from_buffer(mm)
        state.used_size = used
        state.prealloc_size = prealloc
        state.write_to_buffer(mm)


def test_reclaim_intent_caps_admission_without_changing_physical_budget(
    protocol, monkeypatch
):
    ipc_name, component_id = protocol
    native = FakeAllocator(ipc_name)
    token_allocator = types.SimpleNamespace(
        page_size=100,
        size=1000,
        kvcached_allocator=native,
    )
    tree_cache = types.SimpleNamespace(
        token_to_kv_pool_allocator=token_allocator
    )
    scheduler = types.SimpleNamespace(tree_cache=tree_cache)
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", component_id)

    record = commit_reclaim_intent(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:drain",
        semantic_epoch=9,
        target_budget_bytes=40,
        lease_seconds=30.0,
    )
    observed = observe_component_reclaim_intent(scheduler, native)

    assert read_reclaim_intent(ipc_name) == record
    assert observed["observed_active"] is True
    assert admission_reclaim_intent(tree_cache)["target_budget_bytes"] == 40
    assert _gpu_capacity_tokens(tree_cache) == 400
    with RwLockedShm(
        ipc_name, MemInfoStruct.SHM_SIZE, RwLockedShm.RLOCK
    ) as mm:
        assert MemInfoStruct.from_buffer(mm).total_size == 400

    commit_reclaim_intent(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:clear",
        semantic_epoch=10,
        target_budget_bytes=None,
    )
    observed = observe_component_reclaim_intent(scheduler, native)
    assert observed["observed_active"] is False
    assert admission_reclaim_intent(tree_cache) is None
    assert _gpu_capacity_tokens(tree_cache) == 1000


def test_idempotent_command_gets_component_owned_noop_terminal(protocol):
    ipc_name, component_id = protocol
    command = commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:static-high",
        semantic_epoch=45,
        budget_generation=7,
        requested_total_bytes=400,
    )
    repeated = commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:static-high",
        semantic_epoch=45,
        budget_generation=7,
        requested_total_bytes=400,
    )
    assert repeated.command_digest == command.command_digest

    journal = ComponentBudgetTerminalJournal(
        ipc_name=ipc_name,
        component_instance_id=component_id,
        tp_size=1,
    )
    record = journal.observe(FakeAllocator(ipc_name))
    persisted = read_budget_terminal(ipc_name)
    assert record["terminal_status"] == "CONVERGED"
    assert record["strong_terminal"] is True
    assert record["applied_budget_generation"] == 7
    assert persisted["command_digest"] == command.command_digest
    assert persisted["physical_state"]["applied_total_bytes"] == 400


def test_shrink_is_nonterminal_until_logical_and_physical_state_converge(protocol):
    ipc_name, component_id = protocol
    allocator = FakeAllocator(ipc_name)
    journal = ComponentBudgetTerminalJournal(
        ipc_name=ipc_name,
        component_instance_id=component_id,
        tp_size=1,
    )
    commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:bootstrap",
        semantic_epoch=1,
        budget_generation=1,
        requested_total_bytes=400,
    )
    assert journal.observe(allocator)["terminal_status"] == "CONVERGED"

    _set_usage(ipc_name, 180, 60)
    commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:shrink",
        semantic_epoch=2,
        budget_generation=2,
        requested_total_bytes=200,
    )
    applying = journal.observe(allocator)
    assert applying["terminal_status"] == "APPLYING"
    assert applying["strong_terminal"] is False
    assert applying["applied_budget_generation"] == 1

    allocator.mem_size = 50
    allocator.in_shrink = True
    allocator.target_num_blocks = 5
    deferred = journal.observe(allocator)
    assert deferred["reason"] == "DEFERRED_SHRINK_ACTIVE"

    allocator.in_shrink = False
    allocator.target_num_blocks = None
    still_owned = journal.observe(allocator)
    assert still_owned["reason"] == "PHYSICAL_OWNERSHIP_EXCEEDS_TARGET"

    _set_usage(ipc_name, 120, 60)
    converged = journal.observe(allocator)
    assert converged["terminal_status"] == "CONVERGED"
    assert converged["applied_budget_generation"] == 2
    assert converged["memory_epoch"] > applying["memory_epoch"]


def test_tp_terminal_fails_closed_and_timeout_is_not_synthesized(protocol):
    ipc_name, component_id = protocol
    commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:tp2",
        semantic_epoch=1,
        budget_generation=1,
        requested_total_bytes=400,
    )
    journal = ComponentBudgetTerminalJournal(
        ipc_name=ipc_name,
        component_instance_id=component_id,
        tp_size=2,
    )
    record = journal.observe(FakeAllocator(ipc_name))
    assert record["terminal_status"] == "FAILED"
    assert record["reason"] == "TP_AGGREGATED_TERMINAL_UNIMPLEMENTED"
    assert "timeout" not in record


def test_superseded_command_closes_and_later_generation_can_recover(protocol):
    ipc_name, component_id = protocol
    allocator = FakeAllocator(ipc_name)
    journal = ComponentBudgetTerminalJournal(
        ipc_name=ipc_name,
        component_instance_id=component_id,
        tp_size=1,
    )
    # Generation 1 remains applying because the allocator still owns 400 B.
    commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:unfinished-shrink",
        semantic_epoch=1,
        budget_generation=1,
        requested_total_bytes=200,
    )
    assert journal.observe(allocator)["terminal_status"] == "APPLYING"

    # Generation 2 violates single flight and must remain immutably failed.
    commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:superseding",
        semantic_epoch=2,
        budget_generation=2,
        requested_total_bytes=400,
    )
    failed = journal.observe(allocator)
    assert failed["terminal_status"] == "FAILED"
    assert failed["reason"] == "SINGLE_FLIGHT_COMMAND_SUPERSEDED"
    assert journal.observe(allocator)["terminal_status"] == "FAILED"

    # The failed generation is nevertheless closed, so a fresh generation can
    # establish a normal strong terminal instead of failing forever.
    commit_budget_command(
        ipc_name,
        component_instance_id=component_id,
        decision_id="decision:recovery",
        semantic_epoch=3,
        budget_generation=3,
        requested_total_bytes=400,
    )
    recovered = journal.observe(allocator)
    assert recovered["terminal_status"] == "CONVERGED"
    assert recovered["applied_budget_generation"] == 3


def test_generation_conflict_and_missing_meminfo_fail_closed(tmp_path, monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_BUDGET_JOURNAL_DIR", str(tmp_path))
    ipc_name = f"missing_{uuid.uuid4().hex}"
    with pytest.raises(AMEBudgetTerminalError, match="does not exist"):
        commit_budget_command(
            ipc_name,
            component_instance_id="llm:test",
            decision_id="decision:missing",
            semantic_epoch=1,
            budget_generation=1,
            requested_total_bytes=400,
        )
    assert not os.path.exists(get_ipc_path(ipc_name))


def test_protocol_paths_cannot_escape_journal_directory(tmp_path, monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_BUDGET_JOURNAL_DIR", str(tmp_path))
    with pytest.raises(AMEBudgetTerminalError, match="path"):
        budget_protocol_paths("../bad")
