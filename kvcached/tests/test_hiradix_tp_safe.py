"""Tests for the P0 fixes: TP-safe evict_host and write_backup.

These tests verify the behavior of the refactored code without requiring
GPUs, torch.distributed, or SGLang. They use stubs for all external
dependencies.

Run: python -m pytest tests/test_hiradix_tp_safe.py -v
"""

import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from kvcached.integration.sglang.hiradix_cache_patches import (
    HiRadixCachePatch,
    _deterministic_evict_host,
)


# ── Stub infrastructure ──────────────────────────────────────────────


class StubNode:
    _counter = 0

    def __init__(self, parent=None, value=None, host_value=None):
        StubNode._counter += 1
        self.id = StubNode._counter
        self.parent = parent
        self.value = value
        self.host_value = host_value
        self.host_ref_counter = 0
        self.lock_ref = 0
        self.key = (self.id,)
        self.children = {}
        self.session_ids = None
        self.priority = 0
        self.evicted = value is None

    @property
    def backuped(self):
        return self.host_value is not None


def make_host_tree():
    """Build a small radix tree with host-only leaves.

    Structure:
        root
        ├── A  (host_value=[10,11], value=None — host-only leaf)
        └── B  (host_value=[20,21,22], value=None — host-only leaf)
    """
    root = StubNode(value=torch.tensor([0]))
    root.key = ()
    a = StubNode(parent=root, host_value=torch.tensor([10, 11]))
    a.key = (1,)
    b = StubNode(parent=root, host_value=torch.tensor([20, 21, 22]))
    b.key = (2,)
    root.children = {1: a, 2: b}

    class StubCC:
        class mem_pool_host:
            freed = []

            @staticmethod
            def free(indices):
                StubCC.mem_pool_host.freed.append(indices)
                return len(indices)

        @staticmethod
        def evict_host(host_indices):
            StubCC.mem_pool_host.free(host_indices)
            return len(host_indices)

    StubCC.mem_pool_host.freed = []

    cache = types.SimpleNamespace(
        root_node=root,
        cache_controller=StubCC(),
        get_child_key_fn=lambda key: key[-1] if key else None,
        evictable_host_leaves=None,
    )
    return cache, root, a, b, StubCC


# ── Tests for _deterministic_evict_host ──────────────────────────────


class TestDeterministicEvictHost(unittest.TestCase):
    """Test the standalone _deterministic_evict_host function."""

    def setUp(self):
        StubNode._counter = 0

    def test_evicts_smaller_tokens_first(self):
        """Nodes with fewer tokens should be evicted first (lower cost)."""
        cache, root, a, b, cc = make_host_tree()

        # A has 2 tokens, B has 3 — request 2 tokens to free.
        freed = _deterministic_evict_host(cache, num_tokens=2)

        self.assertEqual(freed, 2)
        self.assertIsNone(a.host_value)  # A evicted (2 tokens)
        self.assertIsNotNone(b.host_value)  # B still present
        # A should be removed from root's children
        self.assertNotIn(1, root.children)
        self.assertIn(2, root.children)

    def test_evicts_enough_to_satisfy_request(self):
        """Should evict multiple nodes if needed to satisfy num_tokens."""
        cache, root, a, b, cc = make_host_tree()

        freed = _deterministic_evict_host(cache, num_tokens=5)

        self.assertEqual(freed, 5)
        self.assertIsNone(a.host_value)
        self.assertIsNone(b.host_value)
        self.assertEqual(len(root.children), 0)

    def test_skips_protected_nodes(self):
        """Nodes with host_ref_counter > 0 must be skipped."""
        cache, root, a, b, cc = make_host_tree()
        a.host_ref_counter = 1  # protect A

        freed = _deterministic_evict_host(cache, num_tokens=2)

        # A is protected, so B (3 tokens) must be evicted instead.
        self.assertEqual(freed, 3)
        self.assertIsNotNone(a.host_value)  # A still present
        self.assertIsNone(b.host_value)  # B evicted

    def test_returns_zero_when_nothing_to_evict(self):
        cache, root, a, b, cc = make_host_tree()
        a.host_ref_counter = 1
        b.host_ref_counter = 1

        freed = _deterministic_evict_host(cache, num_tokens=10)
        self.assertEqual(freed, 0)

    def test_returns_zero_for_zero_request(self):
        cache, root, a, b, cc = make_host_tree()
        freed = _deterministic_evict_host(cache, num_tokens=0)
        self.assertEqual(freed, 0)

    def test_respects_time_exceeded_fn(self):
        """Should stop evicting when time_exceeded_fn returns True."""
        cache, root, a, b, cc = make_host_tree()
        call_count = 0

        def time_exceeded():
            nonlocal call_count
            call_count += 1
            return call_count > 1  # Allow first node only

        freed = _deterministic_evict_host(cache, num_tokens=10, time_exceeded_fn=time_exceeded)

        # Should have evicted A (smaller, first in sort) but stopped before B.
        self.assertEqual(freed, 2)
        self.assertIsNone(a.host_value)
        self.assertIsNotNone(b.host_value)

    def test_deterministic_ordering_across_calls(self):
        """Two identical trees should produce the same eviction order."""
        results = []
        for _ in range(3):
            StubNode._counter = 0
            cache, root, a, b, cc = make_host_tree()
            _deterministic_evict_host(cache, num_tokens=2)
            evicted_ids = [
                nid for nid in [1, 2]
                if nid not in root.children
            ]
            results.append(evicted_ids)

        # All runs should evict the same set of node child-keys.
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[1], results[2])


# ── Tests for patched evict_host under TP ────────────────────────────


class TestWrappedEvictHost(unittest.TestCase):
    """Test that _wrapped_evict_host delegates correctly."""

    def setUp(self):
        StubNode._counter = 0

    def _build_patched_cache(self, tp_size=1):
        """Build a HiRadixCache stub and apply the patch."""
        hiradix_module = types.ModuleType("fake_hiradix")

        class HiRadixCache:
            def __init__(self):
                self.root_node = StubNode(value=torch.tensor([0]))
                self.root_node.key = ()
                self.token_to_kv_pool_allocator = types.SimpleNamespace(
                    kvcached_allocator=types.SimpleNamespace(_kvcached_radix_caches=None)
                )
                self.cache_controller = types.SimpleNamespace(ack_write_queue=[])
                self.ongoing_write_through = {}
                self.tp_world_size = tp_size
                self.tp_group = MagicMock() if tp_size > 1 else None
                self.session_to_nodes = {}

            def _split_node(self, key, child, split_len):
                return StubNode(parent=child.parent)

            def writing_check(self, write_back=False):
                pass

            def evict_host(self, num_tokens):
                return num_tokens

            def write_backup(self, node, write_back=False):
                return 1

        hiradix_module.HiRadixCache = HiRadixCache
        HiRadixCachePatch().patch_hiradix_cache(hiradix_module)
        return hiradix_module.HiRadixCache

    def test_tp1_delegates_to_original(self):
        """Under TP=1, evict_host should use the original implementation."""
        CacheClass = self._build_patched_cache(tp_size=1)
        cache = CacheClass()
        # Original evict_host returns num_tokens directly
        result = cache.evict_host(42)
        self.assertEqual(result, 42)

    def test_tp2_uses_deterministic_eviction(self):
        """Under TP>1, evict_host should use _deterministic_evict_host."""
        CacheClass = self._build_patched_cache(tp_size=2)
        cache = CacheClass()

        # Add host-only leaf nodes
        a = StubNode(parent=cache.root_node, host_value=torch.tensor([10, 11]))
        a.key = (1,)
        cache.root_node.children = {1: a}

        # Set up cache_controller with evict_host and mem_pool_host
        freed_indices = []

        class FakeMemPoolHost:
            @staticmethod
            def free(indices):
                freed_indices.append(indices)
                return len(indices)

        cache.cache_controller = types.SimpleNamespace(
            ack_write_queue=[],
            evict_host=lambda hv: FakeMemPoolHost.free(hv),
            mem_pool_host=FakeMemPoolHost(),
        )
        cache.get_child_key_fn = lambda key: key[-1] if key else None
        cache.evictable_host_leaves = None

        result = cache.evict_host(2)

        # Should have evicted node A
        self.assertEqual(result, 2)
        self.assertIsNone(a.host_value)
        self.assertEqual(len(freed_indices), 1)


# ── Tests for patched write_backup under TP ──────────────────────────


class TestWrappedWriteBackup(unittest.TestCase):
    """Test the split-phase write_backup behavior."""

    def setUp(self):
        StubNode._counter = 0

    def _build_patched_cache(self, tp_size=1):
        hiradix_module = types.ModuleType("fake_hiradix")

        class HiRadixCache:
            def __init__(self):
                self.root_node = StubNode(value=torch.tensor([0]))
                self.root_node.key = ()
                self.token_to_kv_pool_allocator = types.SimpleNamespace(
                    kvcached_allocator=types.SimpleNamespace(_kvcached_radix_caches=None)
                )
                self.cache_controller = types.SimpleNamespace(ack_write_queue=[])
                self.ongoing_write_through = {}
                self.tp_world_size = tp_size
                self.tp_group = MagicMock() if tp_size > 1 else None
                self.session_to_nodes = {}
                self.evictable_host_leaves = set()

            def _split_node(self, key, child, split_len):
                return StubNode(parent=child.parent)

            def writing_check(self, write_back=False):
                pass

            def evict_host(self, num_tokens):
                return num_tokens

            def write_backup(self, node, write_back=False):
                node.host_value = torch.tensor([99])
                self.ongoing_write_through[node.id] = node
                return 1

            def inc_lock_ref(self, node):
                node.lock_ref += 1

            def dec_lock_ref(self, node):
                node.lock_ref -= 1

        hiradix_module.HiRadixCache = HiRadixCache
        HiRadixCachePatch().patch_hiradix_cache(hiradix_module)
        return hiradix_module.HiRadixCache

    def test_tp1_delegates_to_original(self):
        """Under TP=1, write_backup should use the original implementation."""
        CacheClass = self._build_patched_cache(tp_size=1)
        cache = CacheClass()
        node = StubNode(value=torch.tensor([1, 2, 3]))

        result = cache.write_backup(node)

        self.assertEqual(result, 1)
        self.assertIsNotNone(node.host_value)

    def test_write_back_true_delegates_to_original(self):
        """write_back=True should always use the original, even under TP."""
        CacheClass = self._build_patched_cache(tp_size=2)
        cache = CacheClass()
        node = StubNode(value=torch.tensor([1, 2, 3]))

        result = cache.write_backup(node, write_back=True)

        self.assertEqual(result, 1)
        self.assertIsNotNone(node.host_value)

    @patch("torch.distributed.all_reduce")
    def test_tp2_async_consensus_success(self, mock_all_reduce):
        """Under TP>1, async write_backup with consensus success should commit."""
        # Mock all_reduce to leave the tensor unchanged (simulating all ranks OK).
        mock_all_reduce.side_effect = lambda tensor, **kwargs: None

        CacheClass = self._build_patched_cache(tp_size=2)
        cache = CacheClass()

        # Set up mem_pool_host
        allocated = []

        class FakeMemPoolHost:
            @staticmethod
            def alloc(n):
                t = torch.arange(n, dtype=torch.int64)
                allocated.append(t)
                return t

            @staticmethod
            def free(indices):
                return len(indices)

            @staticmethod
            def available_size():
                return 1000

        # Set up write_queue + start_writing on cache_controller
        write_ops = []

        cache.cache_controller = types.SimpleNamespace(
            ack_write_queue=[],
            mem_pool_host=FakeMemPoolHost(),
            write_queue=write_ops,
            start_writing=MagicMock(),
        )
        cache.get_child_key_fn = lambda key: key[-1] if key else None

        node = StubNode(value=torch.tensor([1, 2, 3]))

        result = cache.write_backup(node, write_back=False)

        # Should succeed: host_value set, ongoing_write_through updated,
        # lock_ref incremented.
        self.assertGreater(result, 0)
        self.assertIsNotNone(node.host_value)
        self.assertIn(node.id, cache.ongoing_write_through)
        self.assertEqual(node.lock_ref, 1)
        # all_reduce was called for TP consensus
        mock_all_reduce.assert_called_once()

    @patch("torch.distributed.all_reduce")
    def test_tp2_async_consensus_failure_evicts_host_on_all_ranks(self, mock_all_reduce):
        """On consensus failure, ALL ranks call _deterministic_evict_host together."""
        # Simulate one rank failing: all_reduce sets tensor to 0.
        def set_to_zero(tensor, **kwargs):
            tensor.fill_(0)

        mock_all_reduce.side_effect = set_to_zero

        CacheClass = self._build_patched_cache(tp_size=2)
        cache = CacheClass()

        freed = []

        class FakeMemPoolHost:
            @staticmethod
            def alloc(n):
                return torch.arange(n, dtype=torch.int64)

            @staticmethod
            def free(indices):
                freed.append(indices)
                return len(indices)

        # Add a host-only leaf node so _deterministic_evict_host has something to evict
        host_leaf = StubNode(parent=cache.root_node, host_value=torch.tensor([50, 51]))
        host_leaf.key = (99,)
        cache.root_node.children = {99: host_leaf}

        cache.cache_controller = types.SimpleNamespace(
            ack_write_queue=[],
            mem_pool_host=FakeMemPoolHost(),
            write_queue=[],
            start_writing=MagicMock(),
            evict_host=lambda hv: FakeMemPoolHost.free(hv),
        )
        cache.get_child_key_fn = lambda key: key[-1] if key else None
        cache.evictable_host_leaves = None

        node = StubNode(value=torch.tensor([1, 2, 3]))

        result = cache.write_backup(node, write_back=False)

        # Should fail: return 0, no host_value, no ongoing entry.
        self.assertEqual(result, 0)
        self.assertIsNone(node.host_value)
        self.assertNotIn(node.id, cache.ongoing_write_through)
        self.assertEqual(node.lock_ref, 0)
        # The pre-allocated host indices should have been freed (rollback)
        # AND _deterministic_evict_host should have freed the host leaf
        self.assertGreaterEqual(len(freed), 1)
        # The host leaf should have been evicted (tree modified symmetrically)
        self.assertIsNone(host_leaf.host_value)

    @patch("torch.distributed.all_reduce")
    def test_tp2_async_alloc_fails_locally(self, mock_all_reduce):
        """If local alloc fails (even after evict_host), return 0."""
        mock_all_reduce.side_effect = lambda tensor, **kwargs: tensor.fill_(0)

        CacheClass = self._build_patched_cache(tp_size=2)
        cache = CacheClass()

        class FakeMemPoolHost:
            @staticmethod
            def alloc(n):
                return None  # Always OOM

            @staticmethod
            def free(indices):
                return 0

        cache.cache_controller = types.SimpleNamespace(
            ack_write_queue=[],
            mem_pool_host=FakeMemPoolHost(),
        )
        cache.get_child_key_fn = lambda key: key[-1] if key else None

        node = StubNode(value=torch.tensor([1, 2, 3]))

        result = cache.write_backup(node, write_back=False)
        self.assertEqual(result, 0)
        self.assertIsNone(node.host_value)

    def test_tp2_no_tp_group_returns_zero(self):
        """If tp_group is None under TP>1, should safely return 0."""
        CacheClass = self._build_patched_cache(tp_size=2)
        cache = CacheClass()
        cache.tp_group = None  # Deliberately unset

        node = StubNode(value=torch.tensor([1, 2, 3]))
        result = cache.write_backup(node, write_back=False)
        self.assertEqual(result, 0)


class TestWrappedEvict(unittest.TestCase):
    """Test that _wrapped_evict uses deterministic ordering under TP."""

    def setUp(self):
        StubNode._counter = 0

    def _build_patched_cache(self, tp_size=1):
        """Build a HiRadixCache stub and apply the patch."""
        hiradix_module = types.ModuleType("fake_hiradix")

        freed_device = []

        class FakeDeviceAllocator:
            @staticmethod
            def free(indices):
                freed_device.append(indices)

        class EvictParams:
            def __init__(self, num_tokens):
                self.num_tokens = num_tokens

        class EvictResult:
            def __init__(self, num_tokens_evicted):
                self.num_tokens_evicted = num_tokens_evicted

        # Make EvictResult importable from the expected module
        import sys
        fake_base = types.ModuleType("sglang.srt.mem_cache.base_prefix_cache")
        fake_base.EvictResult = EvictResult
        sys.modules["sglang.srt.mem_cache.base_prefix_cache"] = fake_base

        class HiRadixCache:
            def __init__(self):
                self.root_node = StubNode(value=torch.tensor([0]))
                self.root_node.key = ()
                self.root_node.lock_ref = 0
                self.token_to_kv_pool_allocator = types.SimpleNamespace(
                    kvcached_allocator=types.SimpleNamespace(_kvcached_radix_caches=None),
                    free=lambda x: freed_device.append(x),
                )
                self.cache_controller = types.SimpleNamespace(
                    ack_write_queue=[],
                    mem_pool_device_allocator=FakeDeviceAllocator(),
                    write_policy="write_through",
                )
                self.ongoing_write_through = {}
                self.tp_world_size = tp_size
                self.tp_group = MagicMock() if tp_size > 1 else None
                self.session_to_nodes = {}
                self.evictable_size_ = 100
                self.evictable_leaves = set()
                self.evictable_host_leaves = set()

            def _split_node(self, key, child, split_len):
                return StubNode(parent=child.parent)

            def writing_check(self, write_back=False):
                pass

            def evict_host(self, num_tokens):
                return num_tokens

            def write_backup(self, node, write_back=False):
                return 1

            def evict(self, params):
                # Original: uses time-based priority
                return EvictResult(num_tokens_evicted=params.num_tokens)

            def _evict_regular(self, node):
                self.cache_controller.mem_pool_device_allocator.free(node.value)
                num_evicted = len(node.value)
                # Simulate _delete_leaf: remove from parent
                key = node.key[-1] if node.key else None
                if key is not None and node.parent:
                    node.parent.children.pop(key, None)
                node.value = None
                if node in self.evictable_leaves:
                    self.evictable_leaves.discard(node)
                return num_evicted

            def _evict_backuped(self, node):
                self.cache_controller.mem_pool_device_allocator.free(node.value)
                num_evicted = len(node.value)
                node.value = None
                return num_evicted

            def _delete_leaf(self, node):
                key = node.key[-1] if node.key else None
                if key is not None and node.parent:
                    node.parent.children.pop(key, None)

            def _update_leaf_status(self, node):
                pass

            def _update_host_leaf_status(self, node):
                pass

            def update_eviction_metrics(self, num_evicted, start_time):
                pass

        hiradix_module.HiRadixCache = HiRadixCache
        HiRadixCachePatch().patch_hiradix_cache(hiradix_module)
        return hiradix_module.HiRadixCache, freed_device, EvictParams

    def test_tp1_uses_original_evict(self):
        """Under TP=1, evict should use the original implementation."""
        CacheClass, freed, EvictParams = self._build_patched_cache(tp_size=1)
        cache = CacheClass()
        result = cache.evict(EvictParams(num_tokens=42))
        # Original returns num_tokens directly
        self.assertEqual(result.num_tokens_evicted, 42)

    def test_tp2_deterministic_eviction_order(self):
        """Under TP>1, evict should use node-id-based ordering."""
        CacheClass, freed, EvictParams = self._build_patched_cache(tp_size=2)
        cache = CacheClass()

        # Create two leaf nodes with different IDs
        StubNode._counter = 10  # Force known IDs
        a = StubNode(parent=cache.root_node, value=torch.tensor([1, 2]))
        a.key = (1,)
        a.lock_ref = 0
        StubNode._counter = 20
        b = StubNode(parent=cache.root_node, value=torch.tensor([3, 4, 5]))
        b.key = (2,)
        b.lock_ref = 0
        cache.root_node.children = {1: a, 2: b}
        cache.evictable_leaves = {a, b}

        # Request eviction of 2 tokens — should evict node with lower ID first
        result = cache.evict(EvictParams(num_tokens=2))

        self.assertEqual(result.num_tokens_evicted, 2)
        # Node a (id=11, 2 tokens) has lower id — evicted first
        self.assertIsNone(a.value)
        # Node b should still have its value
        self.assertIsNotNone(b.value)

    def test_tp2_eviction_is_deterministic_across_runs(self):
        """Multiple runs with identical setup should produce identical results."""
        evicted_ids_per_run = []
        for _ in range(3):
            StubNode._counter = 0
            CacheClass, freed, EvictParams = self._build_patched_cache(tp_size=2)
            cache = CacheClass()

            nodes = []
            for i in range(5):
                n = StubNode(parent=cache.root_node, value=torch.tensor([i * 10 + 1]))
                n.key = (i,)
                n.lock_ref = 0
                cache.root_node.children[i] = n
                cache.evictable_leaves.add(n)
                nodes.append(n)

            cache.evict(EvictParams(num_tokens=2))
            evicted = [n.id for n in nodes if n.value is None]
            evicted_ids_per_run.append(evicted)

        # All runs should evict the same nodes
        self.assertEqual(evicted_ids_per_run[0], evicted_ids_per_run[1])
        self.assertEqual(evicted_ids_per_run[1], evicted_ids_per_run[2])


if __name__ == "__main__":
    unittest.main()
