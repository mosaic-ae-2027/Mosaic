"""Idle polling stops, but replicated work refreshes capacity before admission."""

from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

from kvcached.integration.sglang.scheduler_patches import (
    _maybe_sync_tp_physical_capacity,
    _tp_physical_capacity_scheduler_idle,
)


def idle_scheduler():
    return SimpleNamespace(
        tp_size=4, tp_group=SimpleNamespace(cpu_group=object()),
        waiting_queue=[], running_batch=SimpleNamespace(reqs=[]),
        last_batch=None, chunked_req=None,
        grammar_manager=SimpleNamespace(grammar_queue=[]),
        _kvcached_tp_physical_capacity_counter=17,
    )


def test_idle_skips_driver_and_collective_but_wakeup_forces_fresh_tp_minimum():
    scheduler = idle_scheduler()
    token_allocator = SimpleNamespace(_kvcached_logical_inuse_blocks=2500)
    manager = SimpleNamespace(available_size=Mock(return_value=700))
    with (
        patch.dict("os.environ", {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "true",
            "KVCACHED_SGLANG_TP_PHYSICAL_CAPACITY_SYNC_INTERVAL": "1024",
        }),
        patch("torch.distributed.is_available", return_value=True),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.all_reduce") as reduce,
    ):
        for _ in range(100):
            assert not _maybe_sync_tp_physical_capacity(
                scheduler, token_allocator, manager
            )
        manager.available_size.assert_not_called()
        reduce.assert_not_called()
        scheduler.waiting_queue.append(object())

        def lower_to_minimum(tensor, op, group):
            assert tensor.item() == 3200
            assert group is scheduler.tp_group.cpu_group
            tensor.fill_(3000)

        reduce.side_effect = lower_to_minimum
        assert _maybe_sync_tp_physical_capacity(scheduler, token_allocator, manager)
        assert token_allocator._kvcached_tp_physical_ceiling_blocks == 3000
        assert manager._kvcached_tp_physical_ceiling_blocks == 3000
        manager.available_size.assert_called_once()
        # Busy work retains periodic synchronization; wakeup is not sticky.
        assert not _maybe_sync_tp_physical_capacity(scheduler, token_allocator, manager)
        reduce.assert_called_once()


@pytest.mark.parametrize("field,value", [
    ("waiting_queue", [object()]),
    ("running_batch", SimpleNamespace(reqs=[object()])),
    ("last_batch", SimpleNamespace(reqs=[object()])),
    ("chunked_req", object()),
    ("running_batch", object()),
    ("grammar_manager", SimpleNamespace(grammar_queue=[object()])),
    ("grammar_manager", object()),
    ("disaggregation_mode", "decode"),
    ("dllm_config", object()),
    ("pp_size", 2),
])
def test_work_or_unknown_batch_layout_never_counts_as_idle(field, value):
    scheduler = idle_scheduler()
    setattr(scheduler, field, value)
    assert not _tp_physical_capacity_scheduler_idle(scheduler)


def test_unknown_scheduler_layout_keeps_conservative_polling():
    assert not _tp_physical_capacity_scheduler_idle(SimpleNamespace(tp_size=4))
