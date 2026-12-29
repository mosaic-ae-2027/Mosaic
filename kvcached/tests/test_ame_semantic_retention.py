from __future__ import annotations

import hashlib
import json
import types

import pytest

import kvcached.integration.sglang.ame_semantic_retention as retention

from ams import make_opaque_scope_digest
from kvcached.integration.sglang.ame_semantic_retention import (
    AMESemanticRetentionError,
    clear_semantic_session_protection,
    clear_provisional_semantic_session_protection,
    component_plan_filename,
    mark_materialized_semantic_session,
    normalize_private_retention_plan,
    preempt_provisional_semantic_session_protection,
    preemptible_semantic_only_locked_node_ids,
    protect_provisional_semantic_session,
    reconcile_private_semantic_retention,
    release_semantic_session_protection,
    retain_only_semantic_session_protection,
    semantic_only_locked_token_blocks,
)


COMPONENT = "parent-engine"
MIB = 1024 * 1024
TARGET = 144 * MIB


def _plan(*, selected: list[str], epoch: int = 7, target: int = TARGET):
    body = {
        "schema_version": "ame.private-semantic-retention-plan.v1",
        "component_instance_id": COMPONENT,
        "target_budget_bytes": target,
        "service_reserve_bytes": 32 * MIB,
        "retention_capacity_bytes": target - 32 * MIB,
        "selected_scope_digests": sorted(selected),
        "selected_resident_bytes": min(len(selected) * 8 * MIB, target - 32 * MIB),
        "selected_avoided_recovery_seconds": float(len(selected)),
        "admitted_exact_recovery_seconds": float(len(selected)),
        "residual_recovery_seconds": 0.0,
        "semantic_epoch": epoch,
        "physical_state_digest": hashlib.sha256(b"physical").hexdigest(),
        "atom_set_digest": hashlib.sha256(b"atoms").hexdigest(),
    }
    encoded = json.dumps(
        body,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode()
    return {**body, "plan_digest": hashlib.sha256(encoded).hexdigest()}


class Node:
    def __init__(self, parent=None, *, resident=True):
        self.parent = parent
        self.children = {}
        self.value = object() if resident else None
        self.session_ids = set()
        self.lock_ref = 0


class Tree:
    def __init__(self):
        self.root_node = Node()
        self.session_to_nodes = {}
        allocator = types.SimpleNamespace(
            mem_size=2 * MIB,
            num_layers=36,
            num_kv_buffers=2,
        )
        self.token_to_kv_pool_allocator = types.SimpleNamespace(kvcached_allocator=allocator)

    def inc_lock_ref(self, node):
        current = node
        while current is not None and current is not self.root_node:
            current.lock_ref += 1
            current = current.parent

    def dec_lock_ref(self, node):
        current = node
        while current is not None and current is not self.root_node:
            current.lock_ref -= 1
            current = current.parent

    def add_session(self, session_id: str):
        first = Node(self.root_node)
        last = Node(first)
        self.root_node.children[f"{session_id}:first"] = first
        first.children[f"{session_id}:last"] = last
        first.session_ids.add(session_id)
        last.session_ids.add(session_id)
        self.session_to_nodes[session_id] = {first, last}
        return first, last


def _write_plan(tmp_path, plan):
    path = tmp_path / "plan.json"
    path.write_text(json.dumps(plan), encoding="utf-8")
    return path


def _replace_plan(path, plan):
    temporary = path.with_suffix(".next")
    temporary.write_text(json.dumps(plan), encoding="utf-8")
    temporary.replace(path)


def test_private_plan_digest_and_accounting_fail_closed():
    scope = make_opaque_scope_digest(COMPONENT, "session-a")
    plan = _plan(selected=[scope])
    assert normalize_private_retention_plan(plan)["plan_digest"] == plan["plan_digest"]

    bad = {**plan, "selected_resident_bytes": TARGET}
    with pytest.raises(AMESemanticRetentionError, match="exceeds"):
        normalize_private_retention_plan(bad)
    assert component_plan_filename(COMPONENT).endswith(".json")


def test_materialized_continuation_yields_after_unmaterialized_bridge():
    tree = Tree()
    _, old = tree.add_session("old-gap")
    _, continuation = tree.add_session("materialized")
    old.value = [0, 1]
    continuation.value = [0, 1]
    assert protect_provisional_semantic_session(tree, "old-gap", old)
    assert protect_provisional_semantic_session(
        tree, "materialized", continuation
    )
    assert mark_materialized_semantic_session(tree, "materialized")

    released = preempt_provisional_semantic_session_protection(
        tree, required_tokens=1
    )

    assert released["released_scope_count"] == 1
    assert "old-gap" not in tree._kvcached_ame_semantic_provisional_set
    assert "materialized" in tree._kvcached_ame_semantic_provisional_set
    assert continuation.lock_ref == 1


def test_reconcile_joins_opaque_digest_and_releases_old_selection(monkeypatch, tmp_path):
    tree = Tree()
    _, last_a = tree.add_session("session-a")
    _, last_b = tree.add_session("session-b")
    scheduler = types.SimpleNamespace(tree_cache=tree)
    path = _write_plan(
        tmp_path,
        _plan(selected=[make_opaque_scope_digest(COMPONENT, "session-a")]),
    )
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)

    applied = reconcile_private_semantic_retention(scheduler)
    assert applied["status"] == "APPLIED"
    assert applied["selected_scope_count"] == 1
    assert applied["protected_scope_count"] == 1
    assert applied["raw_scope_ids_exposed"] is False
    assert last_a.lock_ref == 1
    assert last_b.lock_ref == 0

    _replace_plan(
        path,
        _plan(
            selected=[make_opaque_scope_digest(COMPONENT, "session-b")],
            epoch=8,
        ),
    )
    replaced = reconcile_private_semantic_retention(scheduler)
    assert replaced["status"] == "APPLIED"
    assert last_a.lock_ref == 0
    assert last_b.lock_ref == 1
    assert release_semantic_session_protection(tree, "session-b") is True
    assert last_b.lock_ref == 0


def test_unchanged_private_plan_reuses_parsed_file(monkeypatch, tmp_path):
    tree = Tree()
    tree.add_session("session-a")
    scheduler = types.SimpleNamespace(tree_cache=tree)
    path = _write_plan(
        tmp_path,
        _plan(selected=[make_opaque_scope_digest(COMPONENT, "session-a")]),
    )
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)
    original = retention.read_private_retention_plan
    reads = 0

    def tracked_read(plan_path):
        nonlocal reads
        reads += 1
        return original(plan_path)

    monkeypatch.setattr(retention, "read_private_retention_plan", tracked_read)
    assert reconcile_private_semantic_retention(scheduler)["status"] == "APPLIED"
    for _ in range(20):
        assert reconcile_private_semantic_retention(scheduler)["status"] == "APPLIED"
    assert reads == 1
    _replace_plan(
        path,
        _plan(selected=[make_opaque_scope_digest(COMPONENT, "session-a")], epoch=8),
    )
    assert reconcile_private_semantic_retention(scheduler)["status"] == "APPLIED"
    assert reads == 2


def test_same_plan_drops_detached_ghost_before_reprotecting(monkeypatch, tmp_path):
    tree = Tree()
    first, last = tree.add_session("session-a")
    first.value = [0]
    last.value = [1]
    scheduler = types.SimpleNamespace(tree_cache=tree)
    path = _write_plan(
        tmp_path,
        _plan(selected=[make_opaque_scope_digest(COMPONENT, "session-a")]),
    )
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)

    assert reconcile_private_semantic_retention(scheduler)[
        "protected_scope_count"
    ] == 1
    assert semantic_only_locked_token_blocks(tree) == 2

    # Radix deletion removes the parent edge but weak session ownership can
    # retain the Python nodes.  The unchanged-plan fast path must not treat
    # that detached path as resident or increment its ghost lock again.
    tree.root_node.children.clear()
    result = reconcile_private_semantic_retention(scheduler)

    assert result["stale_protected_scope_count"] == 1
    assert result["protected_scope_count"] == 0
    assert last.lock_ref == 0
    assert first.lock_ref == 0
    assert semantic_only_locked_token_blocks(tree) == 0


def test_wrong_budget_or_stale_epoch_changes_no_lock(monkeypatch, tmp_path):
    tree = Tree()
    _, last = tree.add_session("session-a")
    scheduler = types.SimpleNamespace(tree_cache=tree)
    path = _write_plan(
        tmp_path,
        _plan(
            selected=[make_opaque_scope_digest(COMPONENT, "session-a")],
            target=TARGET + 1,
        ),
    )
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)

    result = reconcile_private_semantic_retention(scheduler)
    assert result["status"] == "TARGET_BUDGET_MISMATCH"
    assert last.lock_ref == 0

    _replace_plan(
        path,
        _plan(
            selected=[make_opaque_scope_digest(COMPONENT, "session-a")],
            epoch=10,
        ),
    )
    assert reconcile_private_semantic_retention(scheduler)["status"] == "APPLIED"
    _replace_plan(
        path,
        _plan(
            selected=[make_opaque_scope_digest(COMPONENT, "session-a")],
            epoch=9,
        ),
    )
    assert reconcile_private_semantic_retention(scheduler)["status"] == "STALE_SEMANTIC_EPOCH"
    assert last.lock_ref == 1
    assert clear_semantic_session_protection(tree) == 1
    assert last.lock_ref == 0


def test_shrink_plan_stages_selection_before_target_budget_exists(monkeypatch, tmp_path):
    tree = Tree()
    _, last = tree.add_session("session-a")
    scheduler = types.SimpleNamespace(tree_cache=tree)
    target = TARGET // 2
    path = _write_plan(
        tmp_path,
        _plan(
            selected=[make_opaque_scope_digest(COMPONENT, "session-a")],
            target=target,
        ),
    )
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)

    staged = reconcile_private_semantic_retention(scheduler)
    assert staged["status"] == "STAGED_FOR_SHRINK"
    assert staged["protected_scope_count"] == 1
    assert last.lock_ref == 1

    allocator = tree.token_to_kv_pool_allocator.kvcached_allocator
    allocator.mem_size //= 2
    applied = reconcile_private_semantic_retention(scheduler)
    assert applied["status"] == "APPLIED"
    assert last.lock_ref == 1


def test_semantic_only_locked_tokens_exclude_native_overlap():
    tree = Tree()
    first, last = tree.add_session("session-a")
    first.value = [0] * 3
    last.value = [0] * 5
    tree.inc_lock_ref(last)
    setattr(tree, "_kvcached_ame_semantic_protection_set", {"session-a": last})
    assert semantic_only_locked_token_blocks(tree) == 8

    # A native request adds another lock along the same path.  The nodes are
    # no longer semantic-only and must remain in the mandatory service reserve.
    tree.inc_lock_ref(last)
    assert semantic_only_locked_token_blocks(tree) == 0


def test_shrink_preemption_distinguishes_exact_plan_from_provisional_lease():
    tree = Tree()
    _, exact_node = tree.add_session("exact")
    _, provisional_node = tree.add_session("provisional")
    tree.inc_lock_ref(exact_node)
    tree.inc_lock_ref(provisional_node)
    setattr(tree, "_kvcached_ame_semantic_protection_set", {"exact": exact_node})
    setattr(tree, "_kvcached_ame_semantic_provisional_set", {"provisional": provisional_node})

    assert preemptible_semantic_only_locked_node_ids(tree) == {
        id(provisional_node),
        id(provisional_node.parent),
    }
    assert id(exact_node) not in preemptible_semantic_only_locked_node_ids(tree)


def test_selective_handoff_retains_only_imminent_session():
    tree = Tree()
    _, last_a = tree.add_session("session-a")
    _, last_b = tree.add_session("session-b")
    tree.inc_lock_ref(last_a)
    tree.inc_lock_ref(last_b)
    setattr(
        tree,
        "_kvcached_ame_semantic_protection_set",
        {"session-a": last_a, "session-b": last_b},
    )

    assert retain_only_semantic_session_protection(tree, {"session-b"}) == 1
    assert last_a.lock_ref == 0
    assert last_b.lock_ref == 1


def test_completion_provisional_is_adopted_by_exact_plan_without_double_lock(monkeypatch, tmp_path):
    tree = Tree()
    _, last = tree.add_session("session-a")
    scheduler = types.SimpleNamespace(tree_cache=tree)
    path = _write_plan(
        tmp_path,
        _plan(selected=[make_opaque_scope_digest(COMPONENT, "session-a")]),
    )
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)

    assert protect_provisional_semantic_session(tree, "session-a", last) is True
    assert last.lock_ref == 1
    assert reconcile_private_semantic_retention(scheduler)["protected_scope_count"] == 1
    assert last.lock_ref == 1
    assert clear_provisional_semantic_session_protection(tree) == 0
    assert release_semantic_session_protection(tree, "session-a") is True
    assert last.lock_ref == 0


def test_unselected_provisional_survives_one_plan_then_expires(monkeypatch, tmp_path):
    tree = Tree()
    _, last = tree.add_session("session-a")
    scheduler = types.SimpleNamespace(tree_cache=tree)
    path = _write_plan(tmp_path, _plan(selected=[]))
    monkeypatch.setenv("KVCACHED_AME_SEMANTIC_RETENTION_PLAN_PATH", str(path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", COMPONENT)

    assert protect_provisional_semantic_session(tree, "session-a", last) is True
    assert reconcile_private_semantic_retention(scheduler)["protected_scope_count"] == 0
    assert last.lock_ref == 1
    assert semantic_only_locked_token_blocks(tree) == 0
    _replace_plan(path, _plan(selected=[], epoch=8))
    second = reconcile_private_semantic_retention(scheduler)
    assert second["expired_provisional_scope_count"] == 1
    assert last.lock_ref == 0
    assert clear_provisional_semantic_session_protection(tree) == 0
