import types

import torch

from kvcached.integration.sglang.hiradix_cache_patches import (
    _kvcached_evict_pages_for_shrink_impl as preview_hiradix,
)
from kvcached.integration.sglang.radix_cache_patches import (
    _kvcached_evict_pages_for_shrink_impl as preview_radix,
)
from kvcached.integration.sglang.shrink_planner import ShrinkReclaimPreview


class _Page:
    def __init__(self, page_id: int):
        self.page_id = page_id
        self.num_kv_blocks = 4

    def num_free_blocks(self) -> int:
        return 0


class _PageAllocator:
    page_size = 4

    def __init__(self):
        self.inuse = 2

    def get_num_inuse_pages(self) -> int:
        return self.inuse

    @staticmethod
    def get_page_id(block_id: int, _block_mem_size: int) -> int:
        return int(block_id) // 4


class _Node:
    def __init__(self, name, values=(), *, parent=None, scopes=()):
        self.name = name
        self.key = tuple(values)
        self.value = None if not values else torch.tensor(values)
        self.parent = parent
        self.children = {}
        self.lock_ref = 0
        self.priority = 0
        self.session_ids = set(scopes)
        self.stale_session_ids = set()
        self.host_value = None
        self.host_ref_counter = 0
        if parent is not None:
            parent.children[name] = self


def _cache():
    pages = _PageAllocator()
    allocator = types.SimpleNamespace(
        page_allocator=pages,
        block_mem_size=1,
        full_pages={0: _Page(0), 1: _Page(1)},
        avail_pages={},
        null_block=[],
    )
    root = _Node("root")
    first = _Node("first", range(0, 4), parent=root, scopes=("s1", "s2"))
    second = _Node("second", range(4, 8), parent=root, scopes=("s3",))
    cache = types.SimpleNamespace(
        disable=False,
        page_size=1,
        root_node=root,
        token_to_kv_pool_allocator=types.SimpleNamespace(
            kvcached_allocator=allocator
        ),
        tp_world_size=1,
        tp_group=None,
    )
    return cache, pages, first, second


def _assert_read_only_preview(result, cache, pages, first, second):
    assert isinstance(result, ShrinkReclaimPreview)
    assert result.status == "EXACT_EVICTABLE_ONLY"
    assert result.requested_reclaim_pages == 1
    assert result.feasible_reclaim_pages == 1
    assert result.selected_page_ids == (0,)
    assert len(result.state_groups) == 1
    assert result.state_groups[0].physically_unique_tokens == 4
    assert result.state_groups[0].resource_scope_ids == ("s1", "s2")
    assert pages.inuse == 2
    assert cache.root_node.children == {"first": first, "second": second}
    assert first.value.tolist() == [0, 1, 2, 3]
    assert second.value.tolist() == [4, 5, 6, 7]


def test_radix_preview_uses_commit_selector_without_mutation():
    cache, pages, first, second = _cache()
    result = preview_radix(cache, 1, _preview_only=True)
    _assert_read_only_preview(result, cache, pages, first, second)
    assert result.host_backup_may_reduce_recovery_debt is False


def test_radix_preview_treats_exact_pl_retention_as_soft_not_native_state():
    cache, pages, first, second = _cache()
    first.lock_ref = 1
    setattr(cache, "_kvcached_ame_semantic_protection_set", {"s1": first})

    result = preview_radix(cache, 1, _preview_only=True)

    _assert_read_only_preview(result, cache, pages, first, second)
    # Preview is side-effect free: it recognizes the entitlement as
    # preemptible without releasing the live CMM lock.
    assert first.lock_ref == 1


def test_radix_preview_keeps_native_lock_overlap_hard():
    cache, pages, first, second = _cache()
    # One semantic ref plus one native request ref on the same path.
    first.lock_ref = 2
    setattr(cache, "_kvcached_ame_semantic_protection_set", {"s1": first})

    result = preview_radix(cache, 1, _preview_only=True)

    assert isinstance(result, ShrinkReclaimPreview)
    assert result.status == "EXACT_EVICTABLE_ONLY"
    assert result.selected_page_ids == (1,)
    assert pages.inuse == 2
    assert first.lock_ref == 2


def test_hiradix_preview_uses_commit_selector_without_mutation():
    cache, pages, first, second = _cache()
    result = preview_hiradix(cache, 1, _preview_only=True)
    _assert_read_only_preview(result, cache, pages, first, second)
    assert result.host_backup_may_reduce_recovery_debt is True


def test_hiradix_preview_fails_closed_for_tp():
    cache, pages, first, second = _cache()
    cache.tp_world_size = 2
    result = preview_hiradix(cache, 1, _preview_only=True)
    assert isinstance(result, ShrinkReclaimPreview)
    assert result.status == "TP_AGGREGATED_PREVIEW_UNIMPLEMENTED"
    assert result.exact_evictable_only is False
    assert pages.inuse == 2
    assert first.value is not None and second.value is not None
