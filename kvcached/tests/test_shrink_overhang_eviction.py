"""Regression tests for in_shrink overhang eviction and PrefillAdder capacity."""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch

from kvcached.integration.sglang.patches import (
    EvictDebugPatch,
    _kvcached_shrink_overhang_tokens,
)
from kvcached.integration.sglang.scheduler_patches import (
    _install_tp_prefill_budget_override,
    _patch_prefill_adder_budget_properties,
)


@dataclass
class _FakeEvictParams:
    num_tokens: int = 0


class _FakeShrinkKVCacheManager:
    def __init__(self, *, alloced: int, target: int, in_shrink: bool = True):
        self.alloced = alloced
        self.target_num_blocks = target
        self.in_shrink = in_shrink

    def _get_num_alloced_blocks(self) -> int:
        return self.alloced

    def available_size(self) -> int:
        if self.in_shrink and self.target_num_blocks is not None:
            return max(0, self.target_num_blocks - self.alloced)
        return 100000 - self.alloced


class _FakeAllocator:
    def __init__(self, kvc_alloc: _FakeShrinkKVCacheManager, page_size: int = 1):
        self.kvcached_allocator = kvc_alloc
        self.page_size = page_size

    def available_size(self) -> int:
        return self.kvcached_allocator.available_size() * self.page_size


class _FakeTreeCache:
    def __init__(
        self,
        allocator: _FakeAllocator,
        evictable_tokens: int,
        max_evict_per_call: int | None = None,
    ):
        self.token_to_kv_pool_allocator = allocator
        self._evictable = evictable_tokens
        self._max_evict_per_call = max_evict_per_call
        self.evict_calls: list[int] = []

    def is_chunk_cache(self) -> bool:
        return False

    def evictable_size(self) -> int:
        return self._evictable

    def protected_size(self) -> int:
        return 0

    def evict(self, params: _FakeEvictParams) -> int:
        req = int(params.num_tokens)
        self.evict_calls.append(req)
        evicted = min(self._evictable, req)
        if self._max_evict_per_call is not None:
            evicted = min(evicted, self._max_evict_per_call)
        self._evictable -= evicted
        blocks_freed = evicted // self.token_to_kv_pool_allocator.page_size
        self.token_to_kv_pool_allocator.kvcached_allocator.alloced -= blocks_freed
        return evicted


def _make_common_mod():
    def evict_from_tree_cache(tree_cache, num_tokens: int):
        if tree_cache is None or tree_cache.is_chunk_cache():
            return
        if tree_cache.token_to_kv_pool_allocator.available_size() < num_tokens:
            tree_cache.evict(_FakeEvictParams(num_tokens=num_tokens))

    return SimpleNamespace(
        EvictParams=_FakeEvictParams,
        evict_from_tree_cache=evict_from_tree_cache,
    )


def test_evict_from_tree_cache_clears_shrink_overhang_plus_need(monkeypatch):
    """Exact OpenCode +LG crash scenario: alloced=61188, target=58368, need=3284."""
    monkeypatch.setenv("ENABLE_KVCACHED", "true")
    monkeypatch.setenv("KVCACHED_SGLANG_EVICT_DEBUG", "false")

    kvc_mgr = _FakeShrinkKVCacheManager(alloced=61188, target=58368, in_shrink=True)
    alloc = _FakeAllocator(kvc_mgr, page_size=1)
    tree = _FakeTreeCache(alloc, evictable_tokens=30018)
    assert _kvcached_shrink_overhang_tokens(alloc) == 2820
    assert alloc.available_size() == 0

    common_mod = _make_common_mod()
    patcher = EvictDebugPatch()
    with patch.object(patcher, "initialize_version_info", return_value=True):
        assert patcher.apply(common_mod)

    common_mod.evict_from_tree_cache(tree, 3284)
    assert tree.evict_calls == [3284 + 2820]
    assert alloc.available_size() == 3284


def test_evict_from_tree_cache_retries_exact_deficit_on_partial_evict(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    kvc_mgr = _FakeShrinkKVCacheManager(alloced=60000, target=58000, in_shrink=True)
    alloc = _FakeAllocator(kvc_mgr, page_size=1)
    # Each evict call frees at most 1800 tokens; need=1000 + overhang=2000 = 3000.
    tree = _FakeTreeCache(alloc, evictable_tokens=10000, max_evict_per_call=1800)

    common_mod = _make_common_mod()
    patcher = EvictDebugPatch()
    with patch.object(patcher, "initialize_version_info", return_value=True):
        assert patcher.apply(common_mod)

    common_mod.evict_from_tree_cache(tree, 1000)
    assert tree.evict_calls == [3000, 1200]
    assert alloc.available_size() == 1000


def test_prefill_adder_deducts_shrink_overhang_with_and_without_cmm_budget(monkeypatch):
    monkeypatch.setenv("ENABLE_KVCACHED", "true")

    class FakePrefillAdder:
        def __init__(self, allocator, tree_cache):
            self.token_to_kv_pool_allocator = allocator
            self.tree_cache = tree_cache
            self.rem_total_token_offset = 500
            self.cur_rem_token_offset = 200
            self.is_hybrid_swa = False
            self.is_hybrid_ssm_cache = False

        @property
        def rem_total_tokens(self):
            return (
                self.token_to_kv_pool_allocator.available_size()
                + self.tree_cache.evictable_size()
                - self.rem_total_token_offset
            )

        @property
        def cur_rem_tokens(self):
            return (
                self.token_to_kv_pool_allocator.available_size()
                + self.tree_cache.evictable_size()
                - self.cur_rem_token_offset
            )

        def add_chunked_req(self, req):
            return req

    _patch_prefill_adder_budget_properties(FakePrefillAdder)

    # Case 1: NO_AMS / NO_CMM (cmm_budget_enabled=False), overhang=2820 > evictable=2000
    monkeypatch.setenv("KVCACHED_SGLANG_CMM_PREFILL_BUDGET", "false")
    kvc_mgr = _FakeShrinkKVCacheManager(alloced=61188, target=58368, in_shrink=True)
    alloc = _FakeAllocator(kvc_mgr, page_size=1)
    tree = _FakeTreeCache(alloc, evictable_tokens=2000)
    adder = FakePrefillAdder(alloc, tree)
    assert adder.rem_total_tokens == (0 + 2000 - 500) - 2820
    assert adder.cur_rem_tokens == (0 + 2000 - 200) - 2820

    # Case 2: CMM prefill budget override enabled — must NOT double-subtract overhang
    monkeypatch.setenv("KVCACHED_SGLANG_CMM_PREFILL_BUDGET", "true")
    tree2 = _FakeTreeCache(alloc, evictable_tokens=10000)
    sched = SimpleNamespace(
        tree_cache=tree2,
        token_to_kv_pool_allocator=alloc,
        waiting_queue=[object()],
        chunked_req=None,
        running_batch=SimpleNamespace(batch_is_full=False),
        grammar_manager=None,
    )
    marker = _install_tp_prefill_budget_override(sched)
    assert marker is not None
    adder2 = FakePrefillAdder(alloc, tree2)
    assert adder2.rem_total_tokens == 10000 - 2820 - 500
    assert adder2.cur_rem_tokens == 10000 - 2820 - 200
