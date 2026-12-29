"""Long prefill must not defer a new budget for many scheduler steps."""
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from kvcached.integration.sglang.scheduler_patches import (
    _maybe_apply_tp_resize_target,
    _tp_resize_prefill_boundary,
)


def scheduler(mode="EXTEND", active=True):
    return SimpleNamespace(tp_size=4, pp_size=1,
        tp_group=SimpleNamespace(cpu_group=object(), ranks=[0, 1, 2, 3]),
        last_batch=SimpleNamespace(forward_mode=SimpleNamespace(name=mode)),
        waiting_queue=[], chunked_req=None,
        running_batch=SimpleNamespace(reqs=[object()] if active else []),
        _kvcached_tp_resize_sync_counter=4)


def test_all_ranks_poll_same_prefill_boundary_and_apply_broadcast_target(monkeypatch):
    monkeypatch.setenv("KVCACHED_SGLANG_TP_RESIZE_SYNC_INTERVAL", "32")
    for rank in range(4):
        state = scheduler()
        allocator = SimpleNamespace(mem_size=100, in_shrink=False,
                                    read_resize_target=Mock(return_value=90), resize=Mock(return_value=True))
        def broadcast(tensor, src, group):
            assert src == 0 and group is state.tp_group.cpu_group
            tensor.fill_(90)
        with patch("torch.distributed.is_available", return_value=True), \
             patch("torch.distributed.is_initialized", return_value=True), \
             patch("kvcached.integration.sglang.scheduler_patches._safe_rank", return_value=rank), \
             patch("torch.distributed.broadcast", side_effect=broadcast) as operation:
            assert _maybe_apply_tp_resize_target(state, allocator)
            operation.assert_called_once()
            allocator.resize.assert_called_once_with(90)
            assert allocator.read_resize_target.call_count == (1 if rank == 0 else 0)


@pytest.mark.parametrize("mode,active", [("DECODE", True), ("EXTEND", False), ("IDLE", False)])
def test_decode_and_empty_scheduler_keep_periodic_polling(monkeypatch, mode, active):
    monkeypatch.setenv("KVCACHED_SGLANG_TP_RESIZE_SYNC_INTERVAL", "32")
    state = scheduler(mode, active)
    allocator = SimpleNamespace(mem_size=100, in_shrink=False)
    with patch("torch.distributed.is_available", return_value=True), \
         patch("torch.distributed.is_initialized", return_value=True), \
         patch("torch.distributed.broadcast") as operation:
        assert not _maybe_apply_tp_resize_target(state, allocator)
        operation.assert_not_called()


def test_chunked_and_queued_prefill_work_triggers_polling():
    state = scheduler(active=False)
    state.chunked_req = object()
    assert _tp_resize_prefill_boundary(state)
    state.chunked_req = None
    state.waiting_queue = [object()]
    assert _tp_resize_prefill_boundary(state)


def test_pipeline_unknown_mode_and_explicit_ablation_preserve_old_behavior(monkeypatch):
    state = scheduler()
    state.pp_size = 2
    assert not _tp_resize_prefill_boundary(state)
    state.pp_size = 1
    state.last_batch = object()
    assert not _tp_resize_prefill_boundary(state)
    monkeypatch.setenv("KVCACHED_SGLANG_TP_RESIZE_PREFILL_SYNC", "0")
    assert not _tp_resize_prefill_boundary(scheduler())


def test_tp1_disables_mid_alloc_local_resize_check():
    state = SimpleNamespace(tp_size=1)
    allocator = SimpleNamespace(
        mem_size=100,
        in_shrink=False,
        maybe_apply_resize_target=Mock(return_value=True),
    )
    assert _maybe_apply_tp_resize_target(state, allocator)
    assert allocator._kvcached_disable_local_resize_check is True
    assert allocator._kvcached_runtime_tp_size == 1
    allocator.maybe_apply_resize_target.assert_called_once_with()
