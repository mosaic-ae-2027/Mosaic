import pytest
from collections import deque

from kvcached import page_allocator as page_allocator_module
from kvcached.page_allocator import PageAllocator


def test_map_pages_rejects_failed_physical_transaction(monkeypatch):
    allocator = PageAllocator.__new__(PageAllocator)
    allocator.contiguous_layout = False
    allocator.page_size = 2 * 1024 * 1024
    allocator.tp_size = 1

    monkeypatch.setattr(
        page_allocator_module,
        "map_to_kv_tensors",
        lambda _offsets: False,
    )

    with pytest.raises(
        RuntimeError,
        match="physical KV page mapping failed transactionally",
    ):
        allocator._map_pages([7])


def _logical_allocator(*, total: int, virtual: int) -> PageAllocator:
    allocator = PageAllocator.__new__(PageAllocator)
    allocator.page_size = 1
    allocator.num_total_pages = total
    allocator._virtual_num_pages = virtual
    allocator.num_free_pages = total
    allocator.free_page_list = deque(range(total))
    allocator.reserved_page_list = deque()
    allocator.reclaimed_page_list = deque(range(virtual - 1, total - 1, -1))
    allocator.reclaimed_mapped_list = deque()
    allocator.reclaim_unmap_inflight = set()
    allocator._lock = page_allocator_module.NoOpLock()
    allocator._update_memory_usage = lambda: None
    allocator.get_num_inuse_pages = lambda: 0
    return allocator


def test_resize_reuses_reclaimed_ids_without_minting_collisions():
    allocator = _logical_allocator(total=83, virtual=94)

    assert allocator.resize(91)
    assert allocator.resize(94)
    assert allocator.num_total_pages == 94
    assert len(set(allocator.free_page_list)) == 94
    assert set(allocator.free_page_list) == set(range(94))


def test_resize_rejects_growth_beyond_native_virtual_domain():
    allocator = _logical_allocator(total=83, virtual=94)

    assert not allocator.resize(95)
    assert allocator.num_total_pages == 83
