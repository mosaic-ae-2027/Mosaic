"""Mapped KV blocks remain usable without querying device-wide free memory."""

import threading
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from kvcached.kv_cache_manager import KVCacheManager
from kvcached.page_allocator import Page


def manager_with_partial_page():
    manager = KVCacheManager.__new__(KVCacheManager)
    manager._lock = threading.RLock()
    manager._wait_post_init = lambda: None
    manager._kvcached_disable_local_resize_check = True
    manager.in_shrink = False
    manager.target_num_blocks = None
    manager.tp_size = 1
    manager.page_size = 64
    manager.block_mem_size = 8
    page = Page(0, 64)
    page.init(8)
    page.alloc(4)
    manager.num_avail_blocks = 4
    manager.reserved_blocks = []
    manager.avail_pages = {0: page}
    manager.full_pages = {}
    manager.page_allocator = SimpleNamespace(
        get_num_free_pages=lambda: 2,
        _physical_guard_active=lambda: True,
        get_num_reserved_pages=lambda: 0,
        get_avail_physical_pages=Mock(return_value=0),
        alloc_page=Mock(side_effect=AssertionError("must not map a new page")),
    )
    return manager


def test_decode_reuses_mapped_blocks_even_when_no_device_memory_is_free():
    manager = manager_with_partial_page()
    manager.page_allocator.get_avail_physical_pages.side_effect = AssertionError(
        "mapped blocks must not query the CUDA driver"
    )
    result = manager.alloc(4)
    assert len(result) == len(set(result)) == 4
    assert manager.num_avail_blocks == 0
    assert 0 in manager.full_pages
    manager.page_allocator.alloc_page.assert_not_called()


def test_new_mapping_is_rejected_when_physical_memory_is_exhausted():
    manager = manager_with_partial_page()
    assert manager.alloc(5) is None
    assert manager.num_avail_blocks == 4
    manager.page_allocator.get_avail_physical_pages.assert_called_once()
    manager.page_allocator.alloc_page.assert_not_called()


def test_new_mapping_still_checks_physical_capacity_before_allocating():
    manager = manager_with_partial_page()
    manager.page_allocator.get_avail_physical_pages.return_value = 1
    manager.page_allocator.alloc_page.side_effect = None
    manager.page_allocator.alloc_page.return_value = Page(1, 64)
    result = manager.alloc(5)
    assert len(result) == len(set(result)) == 5
    manager.page_allocator.get_avail_physical_pages.assert_called_once()
    manager.page_allocator.alloc_page.assert_called_once()


def test_pending_shrink_preserves_target_cap_on_already_mapped_blocks():
    manager = manager_with_partial_page()
    manager.in_shrink = True
    manager.target_num_blocks = 5  # Four used, only one more allowed.
    with patch.dict("os.environ", {"KVCACHED_SHRINK_ADMIT_TO_TARGET": "1"}):
        assert manager.alloc(2) is None
        assert len(manager.alloc(1)) == 1
    manager.page_allocator.alloc_page.assert_not_called()


@pytest.mark.parametrize("tp_size", [1, 4])
def test_shrink_never_uses_unmapped_capacity_in_tp_mode(tp_size):
    manager = manager_with_partial_page()
    manager.tp_size = tp_size
    manager.in_shrink = True
    manager.target_num_blocks = 16
    manager.page_allocator.get_avail_physical_pages.return_value = 0
    assert manager.alloc(5) is None
    manager.page_allocator.alloc_page.assert_not_called()
