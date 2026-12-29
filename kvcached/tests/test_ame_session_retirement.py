from __future__ import annotations

import types
import weakref

from kvcached.integration.sglang.session_kvcache_helpers import (
    node_ownership_provenance,
    retire_session_cache,
)


class _Node:
    def __init__(self, key, value, parent=None, owners=(), host_value=None):
        self.key = key
        self.value = value
        self.host_value = host_value
        self.parent = parent
        self.children = {}
        self.lock_ref = 0
        self.session_ids = set(owners) or None
        self.stale_session_ids = None
        if parent is not None:
            parent.children[key] = self


class _TokenAllocator:
    def __init__(self):
        self.freed = []
        self.pages = types.SimpleNamespace(get_num_inuse_pages=lambda: 4)
        self.kvcached_allocator = types.SimpleNamespace(
            page_allocator=self.pages
        )

    def free(self, value):
        self.freed.append(list(value))


class _Cache:
    def __init__(self):
        self.root_node = _Node("root", [])
        self.token_to_kv_pool_allocator = _TokenAllocator()
        self.session_to_nodes = {}
        self.removed = []

    def _delete_leaf(self, node):
        assert not node.children
        del node.parent.children[node.key]
        node.parent = None

    def _record_remove_event(self, node):
        self.removed.append(node.key)


def test_retirement_prunes_only_unshared_unlocked_session_path() -> None:
    cache = _Cache()
    shared = _Node(
        "shared", [1, 2], cache.root_node, owners=("s1", "s2")
    )
    leaf1 = _Node("s1-leaf", [3], shared, owners=("s1",))
    leaf2 = _Node("s2-leaf", [4], shared, owners=("s2",))
    cache.session_to_nodes = {
        "s1": weakref.WeakSet([shared, leaf1]),
        "s2": weakref.WeakSet([shared, leaf2]),
    }

    first = retire_session_cache(cache, "s1")

    assert first["complete"] is True
    assert first["retired_nodes"] == 1
    assert first["retired_tokens"] == 1
    assert cache.removed == ["s1-leaf"]
    assert shared.session_ids == {"s2"}
    assert "s2-leaf" in shared.children

    second = retire_session_cache(cache, "s2")

    assert second["retired_nodes"] == 2
    assert second["retired_tokens"] == 3
    assert cache.removed == ["s1-leaf", "s2-leaf", "shared"]
    assert cache.root_node.children == {}


def test_retirement_preserves_locked_leaf() -> None:
    cache = _Cache()
    leaf = _Node("locked", [1], cache.root_node, owners=("s1",))
    leaf.lock_ref = 1
    cache.session_to_nodes = {"s1": weakref.WeakSet([leaf])}

    result = retire_session_cache(cache, "s1")

    assert result["metadata_cleared_nodes"] == 1
    assert result["retired_nodes"] == 0
    assert cache.root_node.children["locked"] is leaf
    assert node_ownership_provenance(leaf) == "VACATED"


def test_retirement_does_not_decrement_gpu_evictable_for_host_only_leaf() -> None:
    cache = _Cache()
    cache.evictable_size_ = 0
    leaf = _Node(
        "host-only",
        None,
        cache.root_node,
        owners=("s1",),
        host_value=[1, 2, 3],
    )
    cache.session_to_nodes = {"s1": weakref.WeakSet([leaf])}

    def inherited_delete(node):
        cache.evictable_size_ -= len(node.key)
        del node.parent.children[node.key]
        node.parent = None

    cache._delete_leaf = inherited_delete
    result = retire_session_cache(cache, "s1")

    assert result["retired_nodes"] == 0
    assert result["retired_tokens"] == 0
    assert result["retained_host_only_nodes"] == 1
    assert cache.evictable_size_ == 0
    assert cache.root_node.children["host-only"] is leaf


def test_retirement_releases_device_copy_but_retains_host_backed_leaf() -> None:
    cache = _Cache()
    cache.evictable_size_ = 2
    leaf = _Node(
        "host-backed",
        [1, 2],
        cache.root_node,
        owners=("s1",),
        host_value=[11, 12],
    )
    cache.session_to_nodes = {"s1": weakref.WeakSet([leaf])}

    def evict_backuped(node):
        released = len(node.value)
        cache.evictable_size_ -= released
        node.value = None
        return released

    cache._evict_backuped = evict_backuped
    result = retire_session_cache(cache, "s1")

    assert result["retired_nodes"] == 0
    assert result["retired_tokens"] == 2
    assert result["device_released_host_retained_nodes"] == 1
    assert cache.evictable_size_ == 0
    assert leaf.value is None
    assert leaf.host_value == [11, 12]
    assert cache.root_node.children["host-backed"] is leaf
