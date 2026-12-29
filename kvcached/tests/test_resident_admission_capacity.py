from types import SimpleNamespace
from unittest.mock import Mock
import pytest

from kvcached.kv_cache_manager import KVCacheManager

def capacity(*,free=0,reserved=0,physical=0,guard=True,tp=1,shrink=False,target=5):
    allocator=SimpleNamespace(get_num_free_pages=lambda:free,
        get_num_reserved_pages=lambda:reserved,_physical_guard_active=lambda:guard,
        get_avail_physical_pages=Mock(return_value=physical))
    manager=SimpleNamespace(num_avail_blocks=4,reserved_blocks=[],page_allocator=allocator,
        page_size=64,block_mem_size=8,in_shrink=shrink,target_num_blocks=target,
        tp_size=tp,_get_num_alloced_blocks=lambda:4)
    return manager,allocator

def query(manager,guard=True):
    return KVCacheManager._available_size_locked(manager,include_physical_guard=guard)

def test_fully_mapped_budget_remains_usable_without_driver_query():
    m,a=capacity();a.get_avail_physical_pages.side_effect=AssertionError('unnecessary driver call')
    assert query(m)==4;a.get_avail_physical_pages.assert_not_called()

def test_physically_reserved_pages_remain_usable_at_zero_device_free_memory():
    m,a=capacity(free=2,reserved=2);a.get_avail_physical_pages.side_effect=AssertionError('already mapped')
    assert query(m)==20;a.get_avail_physical_pages.assert_not_called()

@pytest.mark.parametrize('physical,expected',[(0,12),(1,20),(100,20)])
def test_unmapped_pages_still_require_real_free_memory(physical,expected):
    m,a=capacity(free=2,reserved=1,physical=physical)
    assert query(m)==expected;a.get_avail_physical_pages.assert_called_once()

@pytest.mark.parametrize('tp,expected',[(1,1),(4,4)])
def test_shrink_capacity_rules_remain_authoritative(tp,expected,monkeypatch):
    monkeypatch.setenv('KVCACHED_SHRINK_ADMIT_TO_TARGET','1')
    m,a=capacity(free=2,reserved=2,tp=tp,shrink=True)
    assert query(m)==expected;a.get_avail_physical_pages.assert_not_called()

def test_logical_observation_never_queries_device_memory():
    m,a=capacity(free=2,reserved=0)
    assert query(m,False)==20;a.get_avail_physical_pages.assert_not_called()


def test_disabled_ablation_retains_the_original_driver_query(monkeypatch):
    monkeypatch.setenv('KVCACHED_MAPPED_CAPACITY_FASTPATH','0')
    m,a=capacity(free=0,reserved=0)
    assert query(m)==4
    a.get_avail_physical_pages.assert_called_once()
