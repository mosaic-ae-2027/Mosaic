import asyncio
import os
import sys
import time
import types
import unittest
from unittest.mock import patch

from kvcached.integration.sglang.hiradix_cache_patches import (
    HiRadixCachePatch,
)
from kvcached.integration.sglang.radix_cache_patches import (
    RadixCachePatch,
)
from kvcached.integration.sglang.response_patches import (
    ChatCompletionPrefixCacheHitRatePatch,
    _complete_aborted_usage_metadata,
    _compute_prefix_cache_hit_rate,
    _patch_sse_chunk,
)
from kvcached.integration.sglang.patches import (
    _kvcached_scheduler_available_size,
)
from kvcached.integration.sglang.scheduler_patches import (
    SchedulerPatch,
    _CMMDeferredChunkAdmission,
    _best_effort_hard_reset_for_shrink,
    _cmm_prefill_budget_enabled,
    _ensure_native_retraction_marker,
    _install_tp_prefill_budget_override,
    _maybe_reopen_empty_prefill_admission,
    _maybe_sync_tp_physical_capacity,
    _patch_prefill_adder_budget_properties,
    _restore_tp_prefill_budget_override,
    _restore_chunked_req,
    _scheduler_live_request_ids,
    _snapshot_chunked_req,
)
from kvcached.integration.sglang.session_kvcache_helpers import (
    clear_session_metadata,
    clone_session_membership_for_split,
    register_session_on_path,
)
from kvcached.integration.sglang.session_patches import (
    ChatSessionPropagationPatch,
    CompletionSessionPropagationPatch,
    SchedulePolicySessionOwnershipPatch,
    _patch_schedule_policy_lock_ref,
)


class DummyNode:
    def __init__(self, parent=None):
        self.parent = parent
        self.session_ids = None
        self.children = {}
        self.lock_ref = 0
        self.key = None


class DummyCache:
    def __init__(self):
        self.root_node = DummyNode(parent=None)
        self.session_to_nodes = {}


class SessionPatchTests(unittest.TestCase):
    def test_stuck_shrink_accepts_target_reached_after_work_return(self):
        page_allocator = types.SimpleNamespace(inuse=73)
        page_allocator.get_num_inuse_pages = lambda: page_allocator.inuse

        class Batch:
            def __init__(self):
                self.reqs = [types.SimpleNamespace(rid="r1")]
                self.batch_is_full = True

            def is_empty(self):
                return not self.reqs

            def release_req(self, _index, _remaining, _server_args):
                page_allocator.inuse = 1

            def filter_batch(self, *, keep_indices):
                self.reqs = [self.reqs[index] for index in keep_indices]

        batch = Batch()
        scheduler = types.SimpleNamespace(
            running_batch=batch,
            server_args=object(),
            num_retracted_reqs=0,
            queued=[],
        )
        scheduler._add_request_to_queue = (
            lambda req, is_retracted: scheduler.queued.append(
                (req.rid, is_retracted)
            )
        )
        resized = []
        allocator = types.SimpleNamespace(
            page_allocator=page_allocator,
            in_shrink=True,
            target_num_blocks=64,
            _shrink_stale_count=20,
            resize=lambda value: resized.append(value),
            clear=lambda: self.fail("cache clear must be skipped"),
        )

        self.assertTrue(
            _best_effort_hard_reset_for_shrink(
                scheduler,
                allocator,
                target_mem_size=64 * 1024,
                target_num_pages=64,
                retract_running=True,
            )
        )
        self.assertEqual(resized, [64 * 1024])
        self.assertFalse(allocator.in_shrink)
        self.assertIsNone(allocator.target_num_blocks)
        self.assertEqual(scheduler.queued, [("r1", True)])

    def test_tp_scheduler_uses_symmetric_logical_capacity(self):
        manager = types.SimpleNamespace(
            _kvcached_runtime_tp_size=4,
            block_mem_size=8,
            mem_size=32_000,
            available_size=lambda: 3_000,
        )
        allocator = types.SimpleNamespace(
            kvcached_allocator=manager,
            _kvcached_logical_limit_blocks=4_000,
            _kvcached_logical_inuse_blocks=250,
        )
        self.assertEqual(_kvcached_scheduler_available_size(allocator), 3_750)

    def test_tp_scheduler_tracks_committed_shrink_target_without_collective(self):
        manager = types.SimpleNamespace(
            _kvcached_runtime_tp_size=4,
            block_mem_size=8,
            mem_size=32_000,
            in_shrink=True,
            target_num_blocks=3_000,
            available_size=lambda: 3_000,
        )
        allocator = types.SimpleNamespace(
            kvcached_allocator=manager,
            _kvcached_logical_limit_blocks=4_000,
            _kvcached_logical_inuse_blocks=250,
        )
        self.assertEqual(_kvcached_scheduler_available_size(allocator), 2_750)

    def test_tp_scheduler_clamps_to_synchronized_physical_ceiling(self):
        manager = types.SimpleNamespace(
            _kvcached_runtime_tp_size=4,
            block_mem_size=8,
            mem_size=32_000,
            available_size=lambda: 3_000,
        )
        allocator = types.SimpleNamespace(
            kvcached_allocator=manager,
            _kvcached_logical_limit_blocks=4_000,
            _kvcached_logical_inuse_blocks=2_500,
            _kvcached_tp_physical_ceiling_blocks=3_100,
        )
        self.assertEqual(_kvcached_scheduler_available_size(allocator), 600)

    def test_tp_physical_capacity_sync_publishes_minimum_absolute_ceiling(self):
        token_allocator = types.SimpleNamespace(
            _kvcached_logical_inuse_blocks=2_500,
        )
        manager = types.SimpleNamespace(available_size=lambda: 700)
        scheduler = types.SimpleNamespace(
            tp_size=4,
            tp_group=types.SimpleNamespace(cpu_group=object()),
        )

        def fake_all_reduce(tensor, op, group):
            self.assertIs(group, scheduler.tp_group.cpu_group)
            tensor.fill_(3_000)

        with (
            patch.dict(
                os.environ,
                {
                    "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                    "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "true",
                },
                clear=False,
            ),
            patch("torch.distributed.is_available", return_value=True),
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.all_reduce", side_effect=fake_all_reduce),
        ):
            self.assertTrue(
                _maybe_sync_tp_physical_capacity(
                    scheduler, token_allocator, manager
                )
            )

        self.assertEqual(
            token_allocator._kvcached_tp_physical_ceiling_blocks, 3_000
        )
        self.assertEqual(manager._kvcached_tp_physical_ceiling_blocks, 3_000)

    def test_tp_scheduler_excludes_manager_owned_null_block(self):
        manager = types.SimpleNamespace(
            _kvcached_runtime_tp_size=4,
            block_mem_size=8,
            mem_size=32_000,
            null_block=[0],
            available_size=lambda: 3_000,
        )
        allocator = types.SimpleNamespace(
            kvcached_allocator=manager,
            _kvcached_logical_limit_blocks=4_000,
            _kvcached_logical_inuse_blocks=3_791,
        )
        self.assertEqual(_kvcached_scheduler_available_size(allocator), 208)

    def test_single_rank_scheduler_keeps_physical_capacity_guard(self):
        manager = types.SimpleNamespace(
            _kvcached_runtime_tp_size=1,
            available_size=lambda: 3_000,
            logical_available_size=lambda: 4_000,
        )
        self.assertEqual(_kvcached_scheduler_available_size(manager), 3_000)

    def test_native_decode_retraction_is_marked_non_terminal(self):
        observed = []
        req = types.SimpleNamespace(session_id="session-a")

        class ScheduleBatch:
            def __init__(self):
                self.reqs = [req]

            def release_req(self, idx, remaining, server_args):
                observed.append(
                    getattr(self.reqs[idx], "_kvcached_retracting", False)
                )
                return "released"

        batch = ScheduleBatch()
        self.assertTrue(_ensure_native_retraction_marker(batch))

        self.assertEqual(batch.release_req(0, 0, object()), "released")
        self.assertEqual(observed, [True])
        self.assertFalse(hasattr(req, "_kvcached_retracting"))

    def test_dynamic_budget_adapter_requires_original_admission(self):
        with patch.dict(
            os.environ,
            {"KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1"},
            clear=True,
        ):
            self.assertFalse(_cmm_prefill_budget_enabled())
        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
            },
            clear=True,
        ):
            self.assertTrue(_cmm_prefill_budget_enabled())

    def test_explicit_cmm_budget_adapter_is_independent_of_session_admission(self):
        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "false",
                "KVCACHED_SGLANG_CMM_PREFILL_BUDGET": "1",
            },
            clear=True,
        ):
            self.assertTrue(_cmm_prefill_budget_enabled())

    def test_tp1_prefill_adder_uses_cumulative_cmm_capacity(self):
        capacity = {"tokens": 6_423}

        class PrefillAdder:
            def __init__(self, allocator):
                self.token_to_kv_pool_allocator = allocator
                self.rem_total_token_offset = 120
                self.cur_rem_token_offset = 200
                self.is_hybrid_swa = False
                self.is_hybrid_ssm_cache = False

            @property
            def rem_total_tokens(self):
                return (
                    self.token_to_kv_pool_allocator.available_size()
                    - self.rem_total_token_offset
                )

            @property
            def cur_rem_tokens(self):
                return (
                    self.token_to_kv_pool_allocator.available_size()
                    - self.cur_rem_token_offset
                )

            def add_chunked_req(self, req):
                remaining = min(self.rem_chunk_tokens, int(self.rem_total_tokens))
                if remaining <= 0:
                    remaining = self.rem_chunk_tokens
                req.extend_input_len = min(req.extend_input_len, remaining)
                self.can_run_list.append(req)
                return None

        allocator = types.SimpleNamespace(
            available_size=lambda: capacity["tokens"],
            kvcached_allocator=object(),
        )
        tree = types.SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            evictable_size=lambda: 0,
            supports_mamba=lambda: False,
        )
        scheduler = types.SimpleNamespace(
            tp_size=1,
            waiting_queue=[object()],
            chunked_req=None,
            running_batch=types.SimpleNamespace(batch_is_full=False),
            try_preemption=False,
            tree_cache=tree,
            token_to_kv_pool_allocator=allocator,
        )
        _patch_prefill_adder_budget_properties(PrefillAdder)
        adder = PrefillAdder(allocator)
        adder.rem_chunk_tokens = 8_192
        adder.can_run_list = []

        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
            },
        ), patch(
            "kvcached.integration.sglang.scheduler_patches.enable_kvcached",
            return_value=True,
        ):
            marker = _install_tp_prefill_budget_override(scheduler)
            self.assertIsNotNone(marker)
            self.assertEqual(adder.rem_total_tokens, 6_303)
            self.assertEqual(adder.cur_rem_tokens, 6_223)

            # Prefix matching can lock formerly evictable tokens after the
            # initial cap is installed.  The wrapper must retain the native
            # dynamic decrease instead of returning the frozen upper bound.
            capacity["tokens"] = 2_616
            self.assertEqual(adder.rem_total_tokens, 2_496)
            self.assertEqual(adder.cur_rem_tokens, 2_416)
            _restore_tp_prefill_budget_override(marker)

        self.assertEqual(adder.rem_total_tokens, 2_496)
        self.assertEqual(adder.cur_rem_tokens, 2_416)

    def test_tp_prefill_budget_adapter_never_uses_a_collective(self):
        allocator = types.SimpleNamespace(
            available_size=lambda: 4_000,
            kvcached_allocator=object(),
        )
        tree = types.SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            evictable_size=lambda: 500,
            supports_mamba=lambda: False,
        )
        scheduler = types.SimpleNamespace(
            tp_size=4,
            waiting_queue=[object()],
            chunked_req=None,
            running_batch=types.SimpleNamespace(batch_is_full=False),
            try_preemption=False,
            tree_cache=tree,
            token_to_kv_pool_allocator=allocator,
        )

        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
            },
        ), patch(
            "kvcached.integration.sglang.scheduler_patches.enable_kvcached",
            return_value=True,
        ), patch(
            "kvcached.integration.sglang.scheduler_patches.torch.distributed.all_reduce"
        ) as reduce:
            marker = _install_tp_prefill_budget_override(scheduler)

        self.assertIsNotNone(marker)
        self.assertEqual(
            getattr(allocator, "_kvcached_tp_prefill_admission_budget"),
            4_500,
        )
        reduce.assert_not_called()
        _restore_tp_prefill_budget_override(marker)

    def test_chunked_request_is_deferred_when_cmm_capacity_is_exhausted(self):
        capacity = {"tokens": 0}

        class PrefillAdder:
            def __init__(self, allocator):
                self.token_to_kv_pool_allocator = allocator
                self.rem_total_token_offset = 0
                self.cur_rem_token_offset = 0
                self.rem_chunk_tokens = 8_192
                self.can_run_list = []
                self.is_hybrid_swa = False
                self.is_hybrid_ssm_cache = False

            @property
            def rem_total_tokens(self):
                return self.token_to_kv_pool_allocator.available_size()

            @property
            def cur_rem_tokens(self):
                return self.token_to_kv_pool_allocator.available_size()

            def add_chunked_req(self, req):
                # Mirrors the unsafe upstream fallback: a non-positive CMM
                # remainder is replaced with the full chunk allowance.
                remaining = min(self.rem_chunk_tokens, int(self.rem_total_tokens))
                if remaining <= 0:
                    remaining = self.rem_chunk_tokens
                req.extend_input_len = min(req.extend_input_len, remaining)
                self.can_run_list.append(req)
                return None

        allocator = types.SimpleNamespace(
            available_size=lambda: capacity["tokens"],
            kvcached_allocator=object(),
        )
        request = types.SimpleNamespace(extend_input_len=4_954)
        _patch_prefill_adder_budget_properties(PrefillAdder)
        adder = PrefillAdder(allocator)

        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
            },
        ):
            setattr(allocator, "_kvcached_tp_prefill_admission_budget", 0)
            with self.assertRaises(_CMMDeferredChunkAdmission):
                adder.add_chunked_req(request)

        self.assertEqual(request.extend_input_len, 4_954)
        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(
            allocator._kvcached_cmm_deferred_chunk_demand,
            4_955,
        )
        self.assertEqual(allocator._kvcached_cmm_deferred_chunk_count, 1)

    def test_chunked_request_uses_native_path_when_physical_capacity_fits(self):
        capacity = {"tokens": 8_192}

        class PrefillAdder:
            def __init__(self, allocator):
                self.token_to_kv_pool_allocator = allocator
                self.tree_cache = types.SimpleNamespace(evictable_size=lambda: 0)
                self.rem_total_token_offset = 0
                self.cur_rem_token_offset = 0
                self.rem_chunk_tokens = 8_192
                self.can_run_list = []
                self.is_hybrid_swa = False
                self.is_hybrid_ssm_cache = False

            @property
            def rem_total_tokens(self):
                return self.token_to_kv_pool_allocator.available_size()

            @property
            def cur_rem_tokens(self):
                return self.token_to_kv_pool_allocator.available_size()

            def add_chunked_req(self, req):
                remaining = min(self.rem_chunk_tokens, int(self.rem_total_tokens))
                if remaining <= 0:
                    remaining = self.rem_chunk_tokens
                req.extend_input_len = min(req.extend_input_len, remaining)
                self.can_run_list.append(req)
                return None

        allocator = types.SimpleNamespace(
            available_size=lambda: capacity["tokens"],
            kvcached_allocator=object(),
        )
        request = types.SimpleNamespace(extend_input_len=4_954)
        _patch_prefill_adder_budget_properties(PrefillAdder)
        adder = PrefillAdder(allocator)

        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
            },
        ):
            # The native aggregate reservation can be exhausted even when
            # enough physical slots remain for this immediate continuation.
            setattr(allocator, "_kvcached_tp_prefill_admission_budget", 0)
            setattr(allocator, "_kvcached_cmm_deferred_chunk_demand", 8_192)
            retained = adder.add_chunked_req(request)

        self.assertIsNone(retained)
        self.assertEqual(request.extend_input_len, 4_954)
        self.assertEqual(adder.can_run_list, [request])
        self.assertEqual(adder.rem_input_tokens, 0)
        self.assertFalse(
            hasattr(allocator, "_kvcached_cmm_deferred_chunk_demand")
        )

    def test_forced_chunk_requires_strict_native_capacity_headroom(self):
        class PrefillAdder:
            def __init__(self, allocator):
                self.token_to_kv_pool_allocator = allocator
                self.tree_cache = types.SimpleNamespace(evictable_size=lambda: 0)
                self.rem_total_token_offset = 0
                self.cur_rem_token_offset = 0
                self.rem_chunk_tokens = 8_192
                self.page_size = 1
                self.can_run_list = []
                self.is_hybrid_swa = False
                self.is_hybrid_ssm_cache = False

            @property
            def rem_total_tokens(self):
                return self.token_to_kv_pool_allocator.available_size()

            @property
            def cur_rem_tokens(self):
                return self.token_to_kv_pool_allocator.available_size()

            def add_chunked_req(self, req):
                self.can_run_list.append(req)
                return None

        allocator = types.SimpleNamespace(
            available_size=lambda: 8_192,
            kvcached_allocator=object(),
        )
        request = types.SimpleNamespace(extend_input_len=8_192)
        _patch_prefill_adder_budget_properties(PrefillAdder)
        adder = PrefillAdder(allocator)

        with patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_ADMISSION_DYNAMIC_BUDGET": "1",
            },
        ):
            setattr(allocator, "_kvcached_tp_prefill_admission_budget", 0)
            with self.assertRaises(_CMMDeferredChunkAdmission):
                adder.add_chunked_req(request)

        self.assertEqual(adder.can_run_list, [])
        self.assertEqual(
            allocator._kvcached_cmm_deferred_chunk_demand, 8_193
        )

    def test_deferred_chunk_refresh_can_be_rolled_back_before_retry(self):
        old_prefix = object()
        req = types.SimpleNamespace(
            fill_ids=[1, 2],
            prefix_indices=old_prefix,
            extend_input_len=2,
        )
        snapshot = _snapshot_chunked_req(req)
        req.fill_ids = [1, 2, 3, 4]
        req.prefix_indices = object()
        req.extend_input_len = 4
        req.last_node = object()

        _restore_chunked_req(req, snapshot)

        self.assertEqual(req.fill_ids, [1, 2])
        self.assertIs(req.prefix_indices, old_prefix)
        self.assertEqual(req.extend_input_len, 2)
        self.assertFalse(hasattr(req, "last_node"))

    @staticmethod
    def _empty_full_scheduler(*, demand=60, available=30, evictable=40):
        allocator = types.SimpleNamespace(
            page_size=1,
            available_size=lambda: available,
        )
        tree_cache = types.SimpleNamespace(
            token_to_kv_pool_allocator=allocator,
            evictable_size=lambda: evictable,
        )
        req = types.SimpleNamespace(
            rid="waiting-1",
            session_id="session-1",
            origin_input_ids=list(range(demand - 10)),
            sampling_params=types.SimpleNamespace(max_new_tokens=10),
        )
        return types.SimpleNamespace(
            running_batch=types.SimpleNamespace(reqs=[], batch_is_full=True),
            waiting_queue=[req],
            chunked_req=None,
            tree_cache=tree_cache,
            token_to_kv_pool_allocator=allocator,
        )

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "true"})
    def test_empty_full_batch_reopens_once_when_request_fits(self):
        scheduler = self._empty_full_scheduler()

        self.assertTrue(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertFalse(scheduler.running_batch.batch_is_full)
        self.assertEqual(scheduler._kvcached_empty_prefill_reopen_count, 1)

        scheduler.running_batch.batch_is_full = True
        self.assertFalse(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertTrue(scheduler.running_batch.batch_is_full)

        # The same feasible state is retried after the bounded cooldown; it is
        # never permanently blacklisted by one native NO_TOKEN result.
        scheduler._kvcached_empty_prefill_reopen_last_ns = 0
        self.assertTrue(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertEqual(scheduler._kvcached_empty_prefill_reopen_count, 2)

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "false"})
    def test_empty_full_batch_reopens_without_session_admission(self):
        scheduler = self._empty_full_scheduler()

        self.assertTrue(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertFalse(scheduler.running_batch.batch_is_full)
        self.assertEqual(scheduler._kvcached_empty_prefill_reopen_count, 1)

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "true"})
    def test_empty_full_reopen_retries_original_policy_without_second_bound(self):
        scheduler = self._empty_full_scheduler(
            demand=80, available=30, evictable=40
        )
        scheduler.waiting_queue[0].extend_input_len = 20

        self.assertTrue(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertFalse(scheduler.running_batch.batch_is_full)

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "true"})
    def test_empty_full_reopen_does_not_duplicate_native_reservation(self):
        scheduler = self._empty_full_scheduler(
            demand=80, available=30, evictable=40
        )
        scheduler.waiting_queue[0].extend_input_len = 20
        scheduler.waiting_queue[0].sampling_params.max_new_tokens = 60

        self.assertTrue(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertFalse(scheduler.running_batch.batch_is_full)

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "true"})
    def test_empty_full_reopen_covers_post_policy_queue_reordering(self):
        scheduler = self._empty_full_scheduler(
            demand=20, available=30, evictable=40
        )
        scheduler.waiting_queue.append(
            types.SimpleNamespace(
                rid="waiting-2",
                session_id="session-2",
                origin_input_ids=list(range(80)),
                sampling_params=types.SimpleNamespace(max_new_tokens=0),
            )
        )

        self.assertTrue(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertFalse(scheduler.running_batch.batch_is_full)

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "true"})
    def test_empty_full_batch_stays_closed_when_original_gate_pauses_all(self):
        scheduler = self._empty_full_scheduler(
            demand=80, available=30, evictable=40
        )
        scheduler.tree_cache._kvcached_admission_paused = {
            "session-1": None
        }

        self.assertFalse(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertTrue(scheduler.running_batch.batch_is_full)

    @patch.dict(os.environ, {"KVCACHED_SGLANG_ADMISSION_ENABLE": "true"})
    def test_nonempty_running_batch_is_never_reopened(self):
        scheduler = self._empty_full_scheduler()
        scheduler.running_batch.reqs.append(object())

        self.assertFalse(_maybe_reopen_empty_prefill_admission(scheduler))
        self.assertTrue(scheduler.running_batch.batch_is_full)

    def test_compute_prefix_cache_hit_rate_from_usage(self):
        usage = {
            "prompt_tokens": 100,
            "prompt_tokens_details": {"cached_tokens": 80},
        }

        self.assertEqual(_compute_prefix_cache_hit_rate(usage), 0.8)

    def test_aborted_response_gets_complete_zero_usage_metadata(self):
        ret = [
            {
                "meta_info": {
                    "finish_reason": {"type": "abort"},
                    "completion_tokens": 3,
                }
            }
        ]

        _complete_aborted_usage_metadata(ret)

        self.assertEqual(ret[0]["meta_info"]["prompt_tokens"], 0)
        self.assertEqual(ret[0]["meta_info"]["cached_tokens"], 0)
        self.assertEqual(ret[0]["meta_info"]["completion_tokens"], 3)

    def test_normal_response_missing_usage_is_not_silently_rewritten(self):
        ret = [{"meta_info": {"finish_reason": {"type": "stop"}}}]

        _complete_aborted_usage_metadata(ret)

        self.assertNotIn("prompt_tokens", ret[0]["meta_info"])

    def test_compute_prefix_cache_hit_rate_supports_zero_hits(self):
        usage = {"prompt_tokens": 100}

        self.assertEqual(
            _compute_prefix_cache_hit_rate(usage, enable_cache_report=True),
            0.0,
        )
        self.assertEqual(usage["prompt_tokens_details"]["cached_tokens"], 0)

    def test_patch_sse_chunk_injects_prefix_cache_hit_rate(self):
        chunk = (
            'data: {"usage":{"prompt_tokens":100,"completion_tokens":7,'
            '"prompt_tokens_details":{"cached_tokens":80}}}\n\n'
        )

        patched = _patch_sse_chunk(chunk)

        self.assertIn('"prefix_cache_hit_rate":0.8', patched)

    def test_patch_sse_chunk_injects_zero_hit_rate_when_cache_report_enabled(self):
        chunk = 'data: {"choices":[],"usage":{"prompt_tokens":100,"completion_tokens":7}}\n\n'

        patched = _patch_sse_chunk(chunk, enable_cache_report=True)

        self.assertIn('"prompt_tokens_details":{"cached_tokens":0,', patched)
        self.assertIn('"prefix_cache_hit_rate":0.0', patched)

    def test_patch_sse_chunk_does_not_fake_zero_hit_rate_for_intermediate_chunks(self):
        chunk = (
            'data: {"choices":[{"index":0}],"usage":{"prompt_tokens":100,'
            '"completion_tokens":7}}\n\n'
        )

        patched = _patch_sse_chunk(chunk, enable_cache_report=True)

        self.assertEqual(patched, chunk)

    def test_register_and_clear_session_metadata_on_path(self):
        cache = DummyCache()
        node1 = DummyNode(parent=cache.root_node)
        node2 = DummyNode(parent=node1)

        register_session_on_path(cache, node2, "sess-1")
        register_session_on_path(cache, node2, "sess-1")

        self.assertEqual(node1.session_ids, {"sess-1"})
        self.assertEqual(node2.session_ids, {"sess-1"})
        self.assertIn("sess-1", cache.session_to_nodes)

        cleared = clear_session_metadata(cache, "sess-1")
        self.assertEqual(cleared, 2)
        self.assertIsNone(node1.session_ids)
        self.assertIsNone(node2.session_ids)
        self.assertNotIn("sess-1", cache.session_to_nodes)

    def test_clone_session_membership_for_split_updates_reverse_index(self):
        cache = DummyCache()
        child = DummyNode(parent=cache.root_node)
        child.session_ids = {"sess-1", "sess-2"}
        register_session_on_path(cache, child, "sess-1")
        register_session_on_path(cache, child, "sess-2")

        new_node = DummyNode(parent=cache.root_node)
        clone_session_membership_for_split(cache, new_node, child)

        self.assertEqual(new_node.session_ids, {"sess-1", "sess-2"})
        self.assertIn(new_node, cache.session_to_nodes["sess-1"])
        self.assertIn(new_node, cache.session_to_nodes["sess-2"])

    def test_chat_and_completion_patches_propagate_session_params(self):
        chat_module = types.ModuleType("fake_chat")
        completion_module = types.ModuleType("fake_completion")

        class OpenAIServingChat:
            def _convert_to_internal_request(self, request, raw_request=None):
                return types.SimpleNamespace(session_params=None), request

        class OpenAIServingCompletion:
            def _convert_to_internal_request(self, request, raw_request=None):
                return types.SimpleNamespace(session_params=None), request

        chat_module.OpenAIServingChat = OpenAIServingChat
        completion_module.OpenAIServingCompletion = OpenAIServingCompletion

        ChatSessionPropagationPatch().patch_chat(chat_module)
        CompletionSessionPropagationPatch().patch_completion(completion_module)

        request = types.SimpleNamespace(session_params={"id": "sess-1"})
        adapted_chat, _ = OpenAIServingChat()._convert_to_internal_request(request)
        adapted_completion, _ = OpenAIServingCompletion()._convert_to_internal_request(request)

        self.assertEqual(adapted_chat.session_params, {"id": "sess-1"})
        self.assertEqual(adapted_completion.session_params, {"id": "sess-1"})

    def test_chat_completion_response_patch_wraps_non_streaming_response(self):
        chat_module = types.ModuleType("fake_chat_response")

        class ORJSONResponse:
            def __init__(self, content):
                self.content = content

        class FakeResponse:
            def __init__(self, payload):
                self._payload = payload

            def model_dump(self, mode="json", exclude_none=True):
                return self._payload

        class OpenAIServingChat:
            async def _handle_non_streaming_request(
                self, adapted_request, request, raw_request
            ):
                return FakeResponse(
                    {
                        "usage": {
                            "prompt_tokens": 50,
                            "completion_tokens": 10,
                            "prompt_tokens_details": {"cached_tokens": 25},
                        }
                    }
                )

        chat_module.ORJSONResponse = ORJSONResponse
        chat_module.OpenAIServingChat = OpenAIServingChat

        ChatCompletionPrefixCacheHitRatePatch().patch_non_streaming_response(chat_module)

        response = asyncio.run(
            OpenAIServingChat()._handle_non_streaming_request(None, None, None)
        )

        self.assertEqual(
            response.content["usage"]["prompt_tokens_details"]["prefix_cache_hit_rate"],
            0.5,
        )

    def test_chat_completion_response_patch_wraps_streaming_response(self):
        chat_module = types.ModuleType("fake_chat_stream")

        class OpenAIServingChat:
            async def _generate_chat_stream(self, adapted_request, request, raw_request):
                yield (
                    'data: {"usage":{"prompt_tokens":20,"completion_tokens":4,'
                    '"prompt_tokens_details":{"cached_tokens":10}}}\n\n'
                )
                yield "data: [DONE]\n\n"

        chat_module.OpenAIServingChat = OpenAIServingChat

        ChatCompletionPrefixCacheHitRatePatch().patch_streaming_response(chat_module)

        async def _collect():
            return [
                chunk
                async for chunk in OpenAIServingChat()._generate_chat_stream(
                    None, None, None
                )
            ]

        chunks = asyncio.run(_collect())

        self.assertIn('"prefix_cache_hit_rate":0.5', chunks[0])
        self.assertEqual(chunks[1], "data: [DONE]\n\n")

    def test_schedule_policy_patch_registers_session_on_lock(self):
        schedule_policy_module = types.ModuleType("fake_schedule_policy")

        class SchedulePolicy:
            def __init__(self):
                self.tree_cache = types.SimpleNamespace(calls=[])
                self.tree_cache._kvcached_register_session_on_path = (
                    lambda last_node, session_id: self.tree_cache.calls.append((last_node, session_id))
                )

            def _req_inc_lock_ref(self, req):
                return "locked"

        schedule_policy_module.SchedulePolicy = SchedulePolicy

        SchedulePolicySessionOwnershipPatch().patch_schedule_policy(schedule_policy_module)

        policy = SchedulePolicy()
        req = types.SimpleNamespace(last_node="node-1", session_id="sess-1")

        self.assertEqual(policy._req_inc_lock_ref(req), "locked")
        self.assertEqual(policy.tree_cache.calls, [("node-1", "sess-1")])

    def test_scheduler_close_session_aborts_active_requests_and_clears_metadata(self):
        scheduler_module = types.ModuleType("fake_scheduler")

        class AbortReq:
            def __init__(self, rid):
                self.rid = rid

        class CloseSessionReqInput:
            def __init__(self, session_id):
                self.session_id = session_id

        class Scheduler:
            def __init__(self):
                self.sessions = {}
                self.aborted = []
                self.waiting_queue = []
                self.tree_cache = types.SimpleNamespace(
                    cleared=[],
                    _kvcached_clear_session_metadata=lambda session_id: self.tree_cache.cleared.append(session_id),
                )

            def abort_request(self, recv_req):
                self.aborted.append(recv_req.rid)

            def open_session(self, recv_req):
                return types.SimpleNamespace(success=True, session_id=recv_req.session_id)

            def handle_generate_request(self, recv_req):
                return None

            def close_session(self, recv_req):
                self.sessions.pop(recv_req.session_id, None)
                return None

            def get_next_batch_to_run(self):
                return "ok"

        scheduler_module.Scheduler = Scheduler
        scheduler_module.AbortReq = AbortReq
        scheduler_module.CloseSessionReqInput = CloseSessionReqInput

        SchedulerPatch().patch_scheduler(scheduler_module)

        scheduler = Scheduler()
        req_live = types.SimpleNamespace(rid="r1", finished_reason=None)
        req_done = types.SimpleNamespace(rid="r2", finished_reason=object())
        session = types.SimpleNamespace(
            req_nodes={
                "r1": types.SimpleNamespace(req=req_live),
                "r2": types.SimpleNamespace(req=req_done),
            }
        )
        scheduler.sessions["sess-1"] = session
        scheduler.waiting_queue.append(req_live)

        scheduler.close_session(CloseSessionReqInput("sess-1"))

        self.assertEqual(scheduler.aborted, ["r1"])
        self.assertEqual(scheduler.tree_cache.cleared, ["sess-1"])
        self.assertNotIn("sess-1", scheduler.sessions)

    def test_scheduler_live_request_ids_excludes_retained_session_history(self):
        stale = types.SimpleNamespace(rid="stale")
        waiting = types.SimpleNamespace(rid="waiting")
        running = types.SimpleNamespace(rid="running")
        completed_forward = types.SimpleNamespace(
            rid="completed-forward",
            finished=lambda: True,
        )
        scheduler = types.SimpleNamespace(
            waiting_queue=[waiting],
            running_batch=types.SimpleNamespace(reqs=[running]),
            cur_batch=types.SimpleNamespace(reqs=[completed_forward]),
            last_batch=types.SimpleNamespace(reqs=[stale]),
            chunked_req=None,
            sessions={
                "session-a": types.SimpleNamespace(
                    req_nodes={"stale": types.SimpleNamespace(req=stale)}
                )
            },
        )

        self.assertEqual(
            _scheduler_live_request_ids(scheduler),
            {"waiting", "running"},
        )

    def test_schedule_policy_patch_reports_detailed_states(self):
        empty_module = types.ModuleType("fake_empty_schedule_policy")
        state, detail = _patch_schedule_policy_lock_ref(empty_module)
        self.assertEqual(state, "missing_class")
        self.assertIn("PrefillAdder", detail)

        no_helper_module = types.ModuleType("fake_no_helper_schedule_policy")

        class NoLockRefPolicy:
            pass

        no_helper_module.SchedulePolicy = NoLockRefPolicy
        state, detail = _patch_schedule_policy_lock_ref(no_helper_module)
        self.assertEqual(state, "missing_method")
        self.assertIn("NoLockRefPolicy", detail)

    def test_schedule_policy_patch_prefers_prefill_adder_runtime_class(self):
        fake_mod = types.ModuleType("fake_runtime_schedule_policy")

        class PrefillAdder:
            def __init__(self):
                self.tree_cache = types.SimpleNamespace(calls=[])
                self.tree_cache._kvcached_register_session_on_path = (
                    lambda last_node, session_id: self.tree_cache.calls.append((last_node, session_id))
                )

            def _req_inc_lock_ref(self, req):
                self.tree_cache.inc_lock_ref(req.last_node)
                return "ok"

        class SchedulePolicy:
            pass

        PrefillAdder.__module__ = fake_mod.__name__
        SchedulePolicy.__module__ = fake_mod.__name__

        fake_mod.PrefillAdder = PrefillAdder
        fake_mod.SchedulePolicy = SchedulePolicy

        sys.modules[fake_mod.__name__] = fake_mod
        try:
            state, detail = _patch_schedule_policy_lock_ref(fake_mod)
            self.assertEqual(state, "patched")
            self.assertIn("PrefillAdder._req_inc_lock_ref", detail)

            adder = PrefillAdder()
            adder.tree_cache.inc_lock_ref = lambda node: None
            req = types.SimpleNamespace(last_node="node-1", session_id="sess-1")
            self.assertEqual(adder._req_inc_lock_ref(req), "ok")
            self.assertEqual(adder.tree_cache.calls, [("node-1", "sess-1")])
        finally:
            sys.modules.pop(fake_mod.__name__, None)

    def test_schedule_policy_patch_finds_nonstandard_lock_helper_name(self):
        class AltPolicy:
            def __init__(self):
                self.tree_cache = types.SimpleNamespace(calls=[])
                self.tree_cache._kvcached_register_session_on_path = (
                    lambda last_node, session_id: self.tree_cache.calls.append((last_node, session_id))
                )

            def helper(self, req):
                self.tree_cache.inc_lock_ref(req.last_node)
                return "ok"

        alt_module = types.ModuleType("fake_alt_schedule_policy")
        AltPolicy.__module__ = alt_module.__name__
        alt_module.SchedulePolicy = AltPolicy

        state, detail = _patch_schedule_policy_lock_ref(alt_module)
        self.assertEqual(state, "patched")
        self.assertIn("helper", detail)

        policy = AltPolicy()
        req = types.SimpleNamespace(last_node="node-1", session_id="sess-1")
        policy.tree_cache.inc_lock_ref = lambda node: None
        self.assertEqual(policy.helper(req), "ok")
        self.assertEqual(policy.tree_cache.calls, [("node-1", "sess-1")])

    def test_scheduler_shrink_and_session_wrappers_chain_on_get_next(self):
        scheduler_module = types.ModuleType("fake_scheduler_chain")

        class CloseSessionReqInput:
            def __init__(self, session_id):
                self.session_id = session_id

        class AbortReq:
            def __init__(self, rid):
                self.rid = rid

        class Scheduler:
            def __init__(self):
                self.calls = []
                self.closed = []
                self.sessions = {"sess-1": types.SimpleNamespace(req_nodes={})}
                self.tree_cache = types.SimpleNamespace(
                    token_to_kv_pool_allocator=None,
                    _kvcached_clear_session_metadata=lambda session_id: None,
                )
                self._kvcached_session_expire_at = {"sess-1": time.monotonic() - 1}

            def abort_request(self, recv_req):
                self.calls.append(("abort", recv_req.rid))

            def open_session(self, recv_req):
                return types.SimpleNamespace(success=True, session_id=recv_req.session_id)

            def handle_generate_request(self, recv_req):
                self.calls.append("handle_generate")
                return None

            def close_session(self, recv_req):
                self.calls.append(("close", recv_req.session_id))
                self.closed.append(recv_req.session_id)
                self.sessions.pop(recv_req.session_id, None)
                return None

            def get_next_batch_to_run(self):
                self.calls.append("get_next")
                return "ok"

        scheduler_module.Scheduler = Scheduler
        scheduler_module.CloseSessionReqInput = CloseSessionReqInput
        scheduler_module.AbortReq = AbortReq

        SchedulerPatch().patch_scheduler(scheduler_module)

        old_timeout = os.environ.get("KVCACHED_SGLANG_SESSION_TIMEOUT_S")
        os.environ["KVCACHED_SGLANG_SESSION_TIMEOUT_S"] = "1"
        try:
            scheduler = Scheduler()
            result = scheduler.get_next_batch_to_run()
        finally:
            if old_timeout is None:
                os.environ.pop("KVCACHED_SGLANG_SESSION_TIMEOUT_S", None)
            else:
                os.environ["KVCACHED_SGLANG_SESSION_TIMEOUT_S"] = old_timeout

        self.assertEqual(result, "ok")
        self.assertEqual(scheduler.closed, ["sess-1"])
        self.assertIn("get_next", scheduler.calls)

    def test_radix_cache_patch_registers_membership_after_cache_unfinished_req(self):
        radix_module = types.ModuleType("fake_radix")

        class RadixCache:
            def __init__(self):
                self.root_node = DummyNode(parent=None)
                self.session_to_nodes = {}

            def reset(self):
                self.root_node = DummyNode(parent=None)

            def _split_node(self, key, child, split_len):
                return DummyNode(parent=child.parent)

            def cache_unfinished_req(self, req, *args, **kwargs):
                req.last_node = DummyNode(parent=self.root_node)
                return None

        radix_module.RadixCache = RadixCache
        RadixCachePatch().patch_radix_cache(radix_module)

        cache = RadixCache()
        req = types.SimpleNamespace(session_id="sess-1", last_node=None)
        cache.cache_unfinished_req(req)

        self.assertEqual(req.last_node.session_ids, {"sess-1"})
        self.assertIn(req.last_node, cache.session_to_nodes["sess-1"])

    def test_radix_patch_provides_shrink_and_session_features(self):
        radix_module = types.ModuleType("fake_radix_patch")

        class RadixCache:
            def __init__(self):
                self.disable = True
                self.root_node = DummyNode(parent=None)
                allocator = types.SimpleNamespace(_kvcached_radix_caches=None)
                self.token_to_kv_pool_allocator = types.SimpleNamespace(kvcached_allocator=allocator)
                self.evicted = []

            def reset(self):
                self.root_node = DummyNode(parent=None)

            def _split_node(self, key, child, split_len):
                return DummyNode(parent=child.parent)

            def cache_unfinished_req(self, req, *args, **kwargs):
                req.last_node = DummyNode(parent=self.root_node)
                return None

            def evict(self, params):
                self.evicted.append(params)
                return params

        radix_module.RadixCache = RadixCache

        RadixCachePatch().patch_radix_cache(radix_module)

        cache = RadixCache()
        child = DummyNode(parent=cache.root_node)
        child.session_ids = {"sess-1"}
        cache.session_to_nodes = {"sess-1": {child}}
        new_node = cache._split_node(None, child, 1)
        req = types.SimpleNamespace(session_id="sess-1", last_node=None)
        cache.cache_unfinished_req(req)

        self.assertTrue(hasattr(cache, "_kvcached_evict_pages_for_shrink"))
        self.assertTrue(hasattr(cache, "_kvcached_preview_pages_for_shrink"))
        self.assertEqual(new_node.session_ids, {"sess-1"})
        self.assertEqual(req.last_node.session_ids, {"sess-1"})
        self.assertEqual(cache.evict("x"), "x")

    def test_hiradix_patch_provides_shrink_and_session_features(self):
        hiradix_module = types.ModuleType("fake_hiradix_patch")

        class HiRadixCache:
            def __init__(self):
                self.root_node = DummyNode(parent=None)
                self.token_to_kv_pool_allocator = types.SimpleNamespace(
                    kvcached_allocator=types.SimpleNamespace(_kvcached_radix_caches=None)
                )
                self.cache_controller = types.SimpleNamespace(ack_write_queue=[])
                self.ongoing_write_through = {}
                self.tp_world_size = 1

            def _split_node(self, key, child, split_len):
                return DummyNode(parent=child.parent)

            def writing_check(self, write_back=False):
                return "checked"

            def evict_host(self, num_tokens):
                return num_tokens

            def write_backup(self, node, write_back=False):
                return 1

        hiradix_module.HiRadixCache = HiRadixCache

        HiRadixCachePatch().patch_hiradix_cache(hiradix_module)

        cache = HiRadixCache()
        child = DummyNode(parent=cache.root_node)
        child.session_ids = {"sess-1"}
        cache.session_to_nodes = {"sess-1": {child}}

        new_node = cache._split_node(None, child, 1)

        self.assertTrue(hasattr(cache, "_kvcached_evict_pages_for_shrink"))
        self.assertTrue(hasattr(cache, "_kvcached_preview_pages_for_shrink"))
        self.assertTrue(hasattr(cache, "_kvcached_register_session_on_path"))
        self.assertEqual(new_node.session_ids, {"sess-1"})
        self.assertEqual(cache.writing_check(), None)


if __name__ == "__main__":
    os.environ.pop("ENABLE_KVCACHED", None)
    unittest.main()
