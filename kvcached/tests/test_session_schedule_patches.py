# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0

import math
import os
import time
import types
import unittest
import weakref
from unittest.mock import patch as mock_patch

from kvcached.integration.sglang.session_kvcache_helpers import (
    SessionAwareStrategy,
    clear_session_metadata,
    clone_session_membership_for_split,
    register_session_on_path,
    replace_session_path,
)
from kvcached.integration.sglang.session_schedule_stats import (
    SessionScheduleStats,
    clear_session_stats,
    ensure_session_first_request_time,
    estimate_remaining_turns,
    get_session_stats,
    get_session_stats_registry,
    session_aware_max_new_tokens,
    session_future_reservation,
    update_ema_session_length,
    update_session_stats_on_arrival,
)
from kvcached.integration.sglang.session_schedule_patches import (
    SessionSchedulePolicyPatch,
    _aging_aware_sort,
    _semantic_lpm_sort,
)
from kvcached.integration.sglang.scheduler_patches import (
    _ensure_native_retraction_marker,
)
from kvcached.integration.sglang.session_admission_controller import (
    STATUS_ACTIVE,
    STATUS_PAUSED,
    SessionAdmissionState,
    _decision_time,
    _greedy_resume,
    admission_capacity_pressure,
    admission_capacity_relief_frontier,
    defer_admission_for_capacity,
    is_session_paused,
    notify_session_admitted,
    periodic_admission_check,
    reconcile_admission_with_waiting_queue,
    record_prefill_cache_hit,
    update_admission_on_arrival,
    update_admission_on_completion,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

class DummyNode:
    def __init__(self, parent=None, node_id=0):
        self.parent = parent
        self.id = node_id
        self.session_ids = None
        self.stale_session_ids = None
        self.children = {}
        self.value = None
        self.host_value = None
        self.lock_ref = 0
        self.last_access_time = 0.0


class DummyAllocator:
    def __init__(self, available: int = 10000):
        self._available = available

    def available_size(self):
        return self._available


class DummyCache:
    def __init__(self):
        self.root_node = DummyNode()
        self.session_to_nodes = {}
        self.evictable_leaves = set()
        self.token_to_kv_pool_allocator = DummyAllocator()

    def evictable_size(self):
        total = 0
        for node in self.evictable_leaves:
            if node.value is not None:
                total += len(node.value)
        return total


def _make_req(session_id=None, prefix_len=0, origin_len=100, output_ids=None, rid="r1"):
    req = types.SimpleNamespace()
    req.session_id = session_id
    req.rid = rid
    req.prefix_indices = list(range(prefix_len))
    req.origin_input_ids = list(range(origin_len))
    req.output_ids = output_ids or []
    return req


class DynamicCapacityAdmissionTests(unittest.TestCase):
    """GMM capacity feedback extends the original admission state machine."""

    def setUp(self):
        self.cache = DummyCache()
        self.cache.token_to_kv_pool_allocator._available = 100
        self.cache.token_to_kv_pool_allocator.size = 100

    @mock_patch.dict(
        os.environ,
        {"KVCACHED_SGLANG_ADMISSION_LOGICAL_TICKS_PER_S": "10"},
    )
    def test_tp_decision_clock_uses_shared_scheduler_tick(self):
        self.cache.token_to_kv_pool_allocator.kvcached_allocator = (
            types.SimpleNamespace(_kvcached_runtime_tp_size=4)
        )
        self.cache._kvcached_admission_tick_counter = 99

        with mock_patch(
            "kvcached.integration.sglang.session_admission_controller."
            "time.monotonic",
            side_effect=AssertionError("TP policy must not read a local clock"),
        ):
            self.assertEqual(_decision_time(self.cache), 10.0)

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_TICK_EVERY": "8",
            "KVCACHED_SGLANG_ADMISSION_PERIODIC_INTERVAL_S": "2",
            "KVCACHED_SGLANG_ADMISSION_LOGICAL_TICKS_PER_S": "10",
        },
    )
    def test_tp_periodic_reconciliation_uses_logical_cadence(self):
        self.cache.token_to_kv_pool_allocator.kvcached_allocator = (
            types.SimpleNamespace(_kvcached_runtime_tp_size=4)
        )
        self.assertFalse(update_admission_on_arrival(self.cache, "session-a", 10))

        for _ in range(19):
            periodic_admission_check(self.cache)
        self.assertFalse(hasattr(self.cache, "_kvcached_admission_control_stats"))

        periodic_admission_check(self.cache)
        self.assertEqual(
            self.cache._kvcached_admission_control_stats["count"], 1
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_native_decode_retraction_preserves_admission_liveness(self):
        """A decode preemption is not a terminal session event."""

        sid = "session-a"
        req = types.SimpleNamespace(session_id=sid)
        self.assertFalse(update_admission_on_arrival(self.cache, sid, 10))
        state = self.cache._kvcached_admission_state[sid]
        self.assertEqual(state.inflight_count, 1)

        cache = self.cache

        class ScheduleBatch:
            def __init__(self):
                self.reqs = [req]

            def release_req(self, idx, remaining, server_args):
                released = self.reqs[idx]
                # This mirrors the cache-finished hook: only a terminal
                # release may decrement admission accounting.
                if not getattr(released, "_kvcached_retracting", False):
                    update_admission_on_completion(
                        cache, released.session_id
                    )

        batch = ScheduleBatch()
        self.assertTrue(_ensure_native_retraction_marker(batch))
        batch.release_req(0, 0, object())

        self.assertEqual(state.inflight_count, 1)
        self.assertEqual(state.status, STATUS_ACTIVE)
        self.assertFalse(hasattr(req, "_kvcached_retracting"))

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_TICK_EVERY": "1",
        },
    )
    def test_native_rejection_pauses_then_runtime_capacity_reopens_session(self):
        sid = "session-a"
        self.assertFalse(update_admission_on_arrival(self.cache, sid, 10))

        self.assertTrue(defer_admission_for_capacity(self.cache, sid, 120))
        self.assertTrue(is_session_paused(self.cache, sid))
        self.assertEqual(
            admission_capacity_pressure(self.cache),
            {
                "blocked_session_count": 1,
                "progress_blocked_session_count": 1,
                "maximum_demand_tokens": 120,
                "minimum_additional_capacity_tokens": 21,
            },
        )

        # Reconciliation cannot reopen the session while the exact native
        # allocation that failed still cannot fit.
        periodic_admission_check(self.cache)
        self.assertTrue(is_session_paused(self.cache, sid))

        # A GMM expansion changes the same allocator capacity consumed by the
        # original admission policy.  The session is retried, but pressure is
        # retained until the native PrefillAdder actually commits it.
        self.cache.token_to_kv_pool_allocator._available = 121
        self.cache.token_to_kv_pool_allocator.size = 121
        periodic_admission_check(self.cache)
        self.assertFalse(is_session_paused(self.cache, sid))
        pressure = admission_capacity_pressure(self.cache)
        self.assertEqual(pressure["blocked_session_count"], 1)
        self.assertEqual(pressure["progress_blocked_session_count"], 0)
        self.assertEqual(pressure["minimum_additional_capacity_tokens"], 0)

        notify_session_admitted(self.cache, sid)
        self.assertEqual(
            admission_capacity_pressure(self.cache),
            {
                "blocked_session_count": 0,
                "progress_blocked_session_count": 0,
                "maximum_demand_tokens": 0,
                "minimum_additional_capacity_tokens": 0,
            },
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "10",
        },
    )
    def test_proactive_pause_publishes_component_neutral_service_floor(self):
        self.cache.token_to_kv_pool_allocator._available = 100
        self.cache.token_to_kv_pool_allocator.size = 100
        self.cache._kvcached_admission_state = {
            "active": SessionAdmissionState(
                status=STATUS_ACTIVE,
                inflight_count=1,
                last_total_tokens=95,
            ),
            "paused": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_total_tokens=30,
                resident_hint_tokens=20,
                paused_since=1.0,
            ),
        }
        self.cache._kvcached_admission_paused = {"paused": None}

        # required(active)=95+10 buffer, leaving -5 tokens. Resuming the
        # paused session needs (30-20)+10=20, hence a 25-token floor.
        self.assertEqual(
            admission_capacity_pressure(self.cache),
            {
                "blocked_session_count": 1,
                "progress_blocked_session_count": 1,
                "maximum_demand_tokens": 20,
                "minimum_additional_capacity_tokens": 25,
            },
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX": "256",
        },
    )
    def test_relief_frontier_reuses_resume_order_without_mutating_gates(self):
        self.cache.token_to_kv_pool_allocator._available = 100
        self.cache.token_to_kv_pool_allocator.size = 100
        self.cache._kvcached_admission_state = {
            "active": SessionAdmissionState(
                status=STATUS_ACTIVE,
                inflight_count=1,
                last_total_tokens=95,
            ),
            "small": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_total_tokens=30,
                resident_hint_tokens=20,
                paused_since=2.0,
            ),
            "large": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_total_tokens=40,
                resident_hint_tokens=20,
                paused_since=1.0,
            ),
        }
        self.cache._kvcached_admission_paused = {
            "small": None,
            "large": None,
        }

        frontier = admission_capacity_relief_frontier(self.cache)

        self.assertEqual(frontier["baseline_admissible_session_count"], 0)
        self.assertEqual(frontier["live_paused_session_count"], 2)
        self.assertEqual(
            frontier["points"],
            (
                {
                    "additional_capacity_tokens": 5,
                    "additional_admissible_session_count": 1,
                },
                {
                    "additional_capacity_tokens": 25,
                    "additional_admissible_session_count": 2,
                },
            ),
        )
        self.assertTrue(frontier["complete"])
        self.assertEqual(
            self.cache._kvcached_admission_paused,
            {"small": None, "large": None},
        )
        self.assertTrue(
            all(
                self.cache._kvcached_admission_state[sid].status
                == STATUS_PAUSED
                for sid in ("small", "large")
            )
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_relief_frontier_preserves_native_rejection_threshold(self):
        sid = "session-a"
        self.assertFalse(update_admission_on_arrival(self.cache, sid, 10))
        self.assertTrue(defer_admission_for_capacity(self.cache, sid, 120))

        frontier = admission_capacity_relief_frontier(self.cache)

        self.assertEqual(
            frontier["points"],
            (
                {
                    "additional_capacity_tokens": 21,
                    "additional_admissible_session_count": 1,
                },
            ),
        )
        self.assertTrue(is_session_paused(self.cache, sid))

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_unobservable_physical_capacity_cannot_absorb_live_paused_work(self):
        """Observer failure retries native admission instead of deadlocking."""

        sid = "session-a"
        self.cache.token_to_kv_pool_allocator = types.SimpleNamespace(size=100)
        self.assertFalse(update_admission_on_arrival(self.cache, sid, 10))
        self.assertTrue(defer_admission_for_capacity(self.cache, sid, 20))
        pressure = admission_capacity_pressure(self.cache)
        self.assertEqual(pressure["progress_blocked_session_count"], 0)
        self.assertEqual(pressure["minimum_additional_capacity_tokens"], 0)

        # The native allocator is still the commit authority. The CMM merely
        # reopens the gate because an unavailable observer is not evidence
        # that the request is unsafe forever.
        self.assertEqual(_greedy_resume(self.cache), 1)
        self.assertFalse(is_session_paused(self.cache, sid))

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_TICK_EVERY": "1",
            "KVCACHED_SGLANG_ADMISSION_PERIODIC_INTERVAL_S": "100",
        },
    )
    def test_periodic_reconciliation_is_wall_clock_throttled(self):
        self.assertFalse(update_admission_on_arrival(self.cache, "session-a", 10))
        periodic_admission_check(self.cache)
        first = dict(self.cache._kvcached_admission_control_stats)
        periodic_admission_check(self.cache)
        second = dict(self.cache._kvcached_admission_control_stats)

        self.assertEqual(first["count"], 1)
        self.assertEqual(second["count"], 1)

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX": "256",
        },
    )
    def test_resume_all_fit_fast_path_does_not_scan_radix_paths(self):
        self.cache._kvcached_admission_state = {
            "session-a": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_input_len=20,
                paused_since=2.0,
            ),
            "session-b": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_input_len=30,
                paused_since=1.0,
            ),
        }
        self.cache._kvcached_admission_paused = {
            "session-a": None,
            "session-b": None,
        }

        with mock_patch(
            "kvcached.integration.sglang.session_admission_controller."
            "_session_resident_tokens",
            side_effect=AssertionError("all-fit resume must not scan radix paths"),
        ):
            resumed = _greedy_resume(self.cache)

        self.assertEqual(resumed, 2)
        self.assertEqual(self.cache._kvcached_admission_paused, {})
        self.assertTrue(
            all(
                state.status == STATUS_ACTIVE
                for state in self.cache._kvcached_admission_state.values()
            )
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX": "256",
        },
    )
    def test_partial_resume_uses_event_hints_without_radix_scan(self):
        self.cache.token_to_kv_pool_allocator._available = 40
        self.cache.token_to_kv_pool_allocator.size = 40
        self.cache._kvcached_admission_state = {
            "session-a": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_input_len=30,
                resident_hint_tokens=30,
                paused_since=2.0,
            ),
            "session-b": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_input_len=30,
                resident_hint_tokens=30,
                paused_since=1.0,
            ),
        }
        self.cache._kvcached_admission_paused = {
            "session-a": None,
            "session-b": None,
        }

        with mock_patch(
            "kvcached.integration.sglang.session_admission_controller."
            "_session_resident_tokens",
            side_effect=AssertionError("resume hot path must not scan radix paths"),
        ):
            resumed = _greedy_resume(self.cache)

        self.assertEqual(resumed, 2)
        self.assertEqual(self.cache._kvcached_admission_paused, {})

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_native_rejection_invalidates_event_residency_hint(self):
        self.assertFalse(update_admission_on_arrival(self.cache, "session-a", 10))
        record_prefill_cache_hit(self.cache, 8, 2, session_id="session-a")
        state = self.cache._kvcached_admission_state["session-a"]
        self.assertEqual(state.resident_hint_tokens, 10)

        self.assertTrue(defer_admission_for_capacity(self.cache, "session-a", 120))
        self.assertEqual(state.resident_hint_tokens, 0)

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
            "KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX": "256",
        },
    )
    def test_waiting_queue_repairs_banned_session_and_resumes_it(self):
        sid = "session-a"
        self.cache._kvcached_admission_state = {
            sid: SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=0,
                last_input_len=10,
                paused_since=1.0,
            )
        }
        self.cache._kvcached_admission_paused = {sid: None}
        waiting = [types.SimpleNamespace(session_id=sid)]

        repaired = reconcile_admission_with_waiting_queue(self.cache, waiting)

        self.assertEqual(repaired, 1)
        state = self.cache._kvcached_admission_state[sid]
        self.assertEqual(state.inflight_count, 1)
        self.assertEqual(state.status, STATUS_ACTIVE)
        self.assertFalse(is_session_paused(self.cache, sid))

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_waiting_queue_reconciliation_never_double_counts(self):
        sid = "session-a"
        self.cache._kvcached_admission_state = {
            sid: SessionAdmissionState(
                status=STATUS_ACTIVE,
                inflight_count=2,
                last_input_len=10,
            )
        }
        waiting = [types.SimpleNamespace(session_id=sid)]

        repaired = reconcile_admission_with_waiting_queue(self.cache, waiting)

        self.assertEqual(repaired, 0)
        self.assertEqual(
            self.cache._kvcached_admission_state[sid].inflight_count,
            2,
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_native_rejection_yields_unrelated_semantic_soft_locks(self):
        self.assertFalse(update_admission_on_arrival(self.cache, "session-a", 10))
        keep = DummyNode(self.cache.root_node)
        drop = DummyNode(self.cache.root_node)
        self.cache._kvcached_ame_semantic_protection_set = {
            "session-a": keep,
            "session-b": drop,
        }

        self.assertTrue(defer_admission_for_capacity(self.cache, "session-a", 120))

        self.assertEqual(
            self.cache._kvcached_ame_semantic_protection_set,
            {"session-a": keep},
        )
        pressure = self.cache._kvcached_admission_capacity_pressure["session-a"]
        self.assertEqual(pressure["released_semantic_scope_count"], 1)

    @mock_patch.dict(os.environ, {}, clear=True)
    def test_capacity_feedback_is_inert_without_original_admission(self):
        self.assertFalse(
            defer_admission_for_capacity(self.cache, "session-a", 120)
        )
        self.assertEqual(
            admission_capacity_pressure(self.cache),
            {
                "blocked_session_count": 0,
                "progress_blocked_session_count": 0,
                "maximum_demand_tokens": 0,
                "minimum_additional_capacity_tokens": 0,
            },
        )

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_native_no_token_is_the_only_source_of_capacity_pause(self):
        class SchedulePolicy:
            pass

        class CacheAwarePolicy:
            LPM = "lpm"

        class PrefillAdder:
            def __init__(self, tree_cache):
                self.tree_cache = tree_cache
                self.can_run_list = []
                self.new_token_ratio = 1.0

            def add_one_req(
                self, req, has_chunked_req, truncation_align_size=None
            ):
                return types.SimpleNamespace(name="NO_TOKEN")

            def _get_running_request_total_token_offset(self, req):
                return 0

        module = types.SimpleNamespace(
            SchedulePolicy=SchedulePolicy,
            CacheAwarePolicy=CacheAwarePolicy,
            PrefillAdder=PrefillAdder,
            CLIP_MAX_NEW_TOKENS=4096,
        )
        self.assertTrue(SessionSchedulePolicyPatch()._do_patch(module))
        req = types.SimpleNamespace(
            session_id="session-a",
            extend_input_len=64,
            sampling_params=types.SimpleNamespace(max_new_tokens=32),
        )
        self.assertFalse(
            update_admission_on_arrival(self.cache, req.session_id, 64)
        )

        result = PrefillAdder(self.cache).add_one_req(req, False, None)

        self.assertEqual(result.name, "NO_TOKEN")
        self.assertTrue(is_session_paused(self.cache, req.session_id))
        self.assertEqual(
            admission_capacity_pressure(self.cache),
            {
                "blocked_session_count": 1,
                "progress_blocked_session_count": 0,
                "maximum_demand_tokens": 96,
                "minimum_additional_capacity_tokens": 0,
            },
        )


# ===================================================================
# SessionScheduleStats tests
# ===================================================================

class SessionScheduleStatsTests(unittest.TestCase):

    def setUp(self):
        self.cache = DummyCache()

    def test_get_creates_default_stats(self):
        stats = get_session_stats(self.cache, "s1")
        self.assertEqual(stats.request_count, 0)
        self.assertEqual(stats.ema_output_len, 0.0)

    def test_first_update_sets_ema_directly(self):
        prev_req = _make_req(output_ids=list(range(50)))
        update_session_stats_on_arrival(self.cache, "s1", prev_req)
        stats = get_session_stats(self.cache, "s1")
        self.assertEqual(stats.ema_output_len, 50.0)
        self.assertEqual(stats.request_count, 1)

    @mock_patch.dict(os.environ, {"KVCACHED_SGLANG_SCHEDULE_EMA_ALPHA": "0.5"})
    def test_ema_converges_with_constant_input(self):
        for i in range(20):
            prev = _make_req(output_ids=list(range(100)))
            update_session_stats_on_arrival(self.cache, "s1", prev)
        stats = get_session_stats(self.cache, "s1")
        self.assertAlmostEqual(stats.ema_output_len, 100.0, delta=1.0)

    def test_inter_request_interval_tracked(self):
        prev1 = _make_req(output_ids=[1, 2])
        update_session_stats_on_arrival(self.cache, "s1", prev1)
        time.sleep(0.05)
        prev2 = _make_req(output_ids=[1, 2, 3])
        update_session_stats_on_arrival(self.cache, "s1", prev2)
        stats = get_session_stats(self.cache, "s1")
        self.assertGreater(stats.avg_inter_request_interval, 0.0)

    def test_clear_removes_entry(self):
        get_session_stats(self.cache, "s1")
        clear_session_stats(self.cache, "s1")
        registry = get_session_stats_registry(self.cache)
        self.assertNotIn("s1", registry)

    def test_empty_output_ids_handled(self):
        prev = _make_req(output_ids=[])
        update_session_stats_on_arrival(self.cache, "s1", prev)
        stats = get_session_stats(self.cache, "s1")
        self.assertEqual(stats.ema_output_len, 0.0)
        self.assertEqual(stats.request_count, 1)

    def test_ensure_first_request_time(self):
        before = time.monotonic()
        ensure_session_first_request_time(self.cache, "s1")
        after = time.monotonic()
        stats = get_session_stats(self.cache, "s1")
        self.assertGreaterEqual(stats.first_request_time, before)
        self.assertLessEqual(stats.first_request_time, after)

    def test_ensure_first_request_time_is_idempotent(self):
        ensure_session_first_request_time(self.cache, "s1")
        t1 = get_session_stats(self.cache, "s1").first_request_time
        time.sleep(0.01)
        ensure_session_first_request_time(self.cache, "s1")
        t2 = get_session_stats(self.cache, "s1").first_request_time
        self.assertEqual(t1, t2)


# ===================================================================
# 1A: Predicted Output Reservation tests
# ===================================================================

class PredictedOutputTests(unittest.TestCase):

    def setUp(self):
        self.cache = DummyCache()

    def test_fallback_to_clip_no_session(self):
        req = _make_req(session_id=None)
        result = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertEqual(result, 4096)

    def test_fallback_to_clip_low_count(self):
        req = _make_req(session_id="s1")
        stats = get_session_stats(self.cache, "s1")
        stats.request_count = 1
        stats.ema_output_len = 200.0
        result = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertEqual(result, 4096)

    def test_ema_without_tail_history_stays_fail_closed(self):
        req = _make_req(session_id="s1")
        stats = get_session_stats(self.cache, "s1")
        stats.request_count = 5
        stats.ema_output_len = 200.0
        stats.last_output_len = 210
        result = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertEqual(result, 4096)

    def test_tail_history_uses_default_p95_nearest_rank(self):
        req = _make_req(session_id="s1")
        stats = get_session_stats(self.cache, "s1")
        stats.output_history.extend([100, 200, 300, 400])
        result = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertEqual(result, 400)

    @mock_patch.dict(
        os.environ, {"KVCACHED_SGLANG_SCHEDULE_RESERVE_QUANTILE": "0.5"}
    )
    def test_tail_quantile_is_configurable(self):
        req = _make_req(session_id="s1")
        stats = get_session_stats(self.cache, "s1")
        stats.output_history.extend([100, 200, 300, 400])
        result = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertEqual(result, 200)

    def test_never_exceeds_clip(self):
        req = _make_req(session_id="s1")
        stats = get_session_stats(self.cache, "s1")
        stats.output_history.extend([5_000] * 4)
        result = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertEqual(result, 4096)

    def test_budget_savings_vs_default(self):
        """Session-aware prediction saves budget vs CLIP default."""
        req = _make_req(session_id="s1")
        stats = get_session_stats(self.cache, "s1")
        stats.request_count = 5
        stats.ema_output_len = 233.0
        stats.last_output_len = 250
        stats.output_history.extend([200, 220, 230, 250])
        predicted = session_aware_max_new_tokens(req, self.cache, 4096)
        self.assertLess(predicted, 4096)
        savings = 4096 - predicted
        self.assertGreater(savings / 4096, 0.5)  # at least 50% savings


# ===================================================================
# 1B: Future-Turn KV Reservation tests
# ===================================================================

class FutureTurnReservationTests(unittest.TestCase):

    def setUp(self):
        self.cache = DummyCache()

    def test_no_reserve_without_history(self):
        stats = SessionScheduleStats(request_count=1, ema_output_len=200.0)
        result = session_future_reservation(self.cache, stats, 200.0)
        self.assertEqual(result, 0)

    def test_no_reserve_zero_ema(self):
        stats = SessionScheduleStats(request_count=5, ema_output_len=0.0)
        result = session_future_reservation(self.cache, stats, 0.0)
        self.assertEqual(result, 0)

    def test_reserve_proportional_to_ema(self):
        # Set up global EMA session length
        update_ema_session_length(self.cache, 10)
        stats_low = SessionScheduleStats(request_count=3, ema_output_len=100.0)
        stats_high = SessionScheduleStats(request_count=3, ema_output_len=500.0)
        r_low = session_future_reservation(self.cache, stats_low, 100.0)
        r_high = session_future_reservation(self.cache, stats_high, 500.0)
        self.assertGreater(r_high, r_low)

    def test_reserve_decreases_with_step(self):
        """Later steps have lower reservation (exponential decay)."""
        update_ema_session_length(self.cache, 10)
        ema = 233.0
        stats_early = SessionScheduleStats(request_count=2, ema_output_len=ema)
        stats_late = SessionScheduleStats(request_count=8, ema_output_len=ema)
        r_early = session_future_reservation(self.cache, stats_early, ema)
        r_late = session_future_reservation(self.cache, stats_late, ema)
        self.assertGreater(r_early, r_late)

    def test_combined_1a_1b_less_than_clip(self):
        """1A + 1B should be less than CLIP for typical agent scenarios."""
        update_ema_session_length(self.cache, 10)
        ema = 233.0
        stats = SessionScheduleStats(request_count=3, ema_output_len=ema, last_output_len=230)
        stats.output_history.extend([200, 220, 230, 250])
        req = _make_req(session_id="s1")
        get_session_stats(self.cache, "s1")  # ensure registry
        reg = get_session_stats_registry(self.cache)
        reg["s1"] = stats

        predicted = session_aware_max_new_tokens(req, self.cache, 4096)
        future = session_future_reservation(self.cache, stats, ema)
        total = predicted + future
        self.assertLess(total, 4096)

    @mock_patch.dict(os.environ, {"KVCACHED_SGLANG_SCHEDULE_FUTURE_DISCOUNT": "0.3"})
    def test_discount_reduces_reserve(self):
        update_ema_session_length(self.cache, 10)
        stats = SessionScheduleStats(request_count=3, ema_output_len=200.0)
        r = session_future_reservation(self.cache, stats, 200.0)
        # With discount=0.3 instead of default 0.5, reserve should be smaller
        # remaining ≈ 10*exp(-0.14*3) ≈ 6.57 → reserve = 200*6.57*0.3 ≈ 394
        self.assertGreater(r, 0)
        self.assertLess(r, 500)


# ===================================================================
# 1B: Remaining turns estimation tests
# ===================================================================

class RemainingTurnsEstimationTests(unittest.TestCase):

    def setUp(self):
        self.cache = DummyCache()

    def test_fallback_when_no_sessions_completed(self):
        remaining = estimate_remaining_turns(self.cache, 0)
        self.assertEqual(remaining, 50.0)

    def test_exponential_decay(self):
        update_ema_session_length(self.cache, 10)
        r0 = estimate_remaining_turns(self.cache, 0)
        r5 = estimate_remaining_turns(self.cache, 5)
        r10 = estimate_remaining_turns(self.cache, 10)
        # Monotonically decreasing
        self.assertGreater(r0, r5)
        self.assertGreater(r5, r10)
        # r0 ≈ 10 (= L)
        self.assertAlmostEqual(r0, 10.0, delta=0.1)
        # r5 ≈ 10 * exp(-0.14*5) ≈ 4.97
        self.assertAlmostEqual(r5, 10 * math.exp(-0.14 * 5), delta=0.1)

    def test_minimum_is_one(self):
        update_ema_session_length(self.cache, 10)
        r = estimate_remaining_turns(self.cache, 100)
        self.assertGreaterEqual(r, 1.0)

    def test_update_ema_session_length(self):
        update_ema_session_length(self.cache, 10)
        ema = getattr(self.cache, "_kvcached_ema_session_length", 0)
        self.assertEqual(ema, 10.0)  # first update sets directly

        update_ema_session_length(self.cache, 20)
        ema = getattr(self.cache, "_kvcached_ema_session_length", 0)
        # EMA with alpha=0.1: (1-0.1)*10 + 0.1*20 = 11.0
        self.assertAlmostEqual(ema, 11.0, delta=0.01)


# ===================================================================
# SessionAwareStrategy priority tests
# ===================================================================

class SessionAwareStrategyPriorityTests(unittest.TestCase):

    def _make_strategy(self, cache=None):
        c = cache or DummyCache()
        strategy = SessionAwareStrategy(cache=c)
        return strategy, c

    def test_device_uses_lru_within_same_tier(self):
        strategy, cache = self._make_strategy()
        node_old = DummyNode(node_id=1)
        node_old.session_ids = {"s1"}
        node_old.last_access_time = 10.0
        node_new = DummyNode(node_id=2)
        node_new.session_ids = {"s2"}
        node_new.last_access_time = 20.0

        self.assertLess(strategy.get_priority(node_old), strategy.get_priority(node_new))

    def test_host_uses_lru_within_same_tier(self):
        strategy, _cache = self._make_strategy()

        node_old = DummyNode(node_id=1)
        node_old.stale_session_ids = {"s1"}
        node_old.host_value = [1]
        node_old.last_access_time = 10.0

        node_new = DummyNode(node_id=2)
        node_new.stale_session_ids = {"s2"}
        node_new.host_value = [1]
        node_new.last_access_time = 20.0

        self.assertLess(strategy.get_priority(node_old), strategy.get_priority(node_new))

    def test_tier_order_is_no_session_then_stale_then_active(self):
        strategy, _cache = self._make_strategy()

        node_no_session = DummyNode(node_id=1)
        node_no_session.last_access_time = 100.0

        node_stale = DummyNode(node_id=2)
        node_stale.stale_session_ids = {"s1"}
        node_stale.last_access_time = 1.0

        node_active = DummyNode(node_id=3)
        node_active.session_ids = {"s1"}
        node_active.last_access_time = 1.0

        self.assertLess(strategy.get_priority(node_no_session), strategy.get_priority(node_stale))
        self.assertLess(strategy.get_priority(node_stale), strategy.get_priority(node_active))

    def test_shared_nodes_evicted_after_single_owner(self):
        strategy, _cache = self._make_strategy()

        node_shared = DummyNode(node_id=1)
        node_shared.session_ids = {"s1", "s2"}
        node_shared.last_access_time = 10.0

        node_single = DummyNode(node_id=2)
        node_single.session_ids = {"s1"}
        node_single.last_access_time = 20.0

        # Shared node has more active sessions → higher priority → evicted later
        self.assertGreater(strategy.get_priority(node_shared), strategy.get_priority(node_single))

    def test_extra_cache_attrs_do_not_affect_priority(self):
        strategy, cache = self._make_strategy()
        cache._some_unrelated_attr = {"s1": 999}

        node_a = DummyNode(node_id=1)
        node_a.session_ids = {"s1"}
        node_a.last_access_time = 50.0

        node_b = DummyNode(node_id=2)
        node_b.session_ids = {"s2"}
        node_b.last_access_time = 50.0

        self.assertEqual(strategy.get_priority(node_a), strategy.get_priority(node_b))

    def test_register_session_on_path_marks_current_path_active(self):
        cache = DummyCache()
        node1 = DummyNode(parent=cache.root_node, node_id=1)
        node2 = DummyNode(parent=node1, node_id=2)

        register_session_on_path(cache, node2, "sess-1")

        self.assertEqual(node1.session_ids, {"sess-1"})
        self.assertEqual(node2.session_ids, {"sess-1"})
        self.assertIsNone(node1.stale_session_ids)
        self.assertIsNone(node2.stale_session_ids)

    def test_replace_session_path_demotes_old_path_to_stale(self):
        cache = DummyCache()
        node1 = DummyNode(parent=cache.root_node, node_id=1)
        node2 = DummyNode(parent=node1, node_id=2)
        new_node = DummyNode(parent=cache.root_node, node_id=3)

        register_session_on_path(cache, node2, "sess-1")
        replace_session_path(cache, new_node, "sess-1")

        self.assertEqual(node1.stale_session_ids, {"sess-1"})
        self.assertEqual(node2.stale_session_ids, {"sess-1"})
        self.assertEqual(new_node.session_ids, {"sess-1"})
        self.assertIsNone(new_node.stale_session_ids)

    def test_clone_session_membership_for_split_copies_active_and_stale_only(self):
        cache = DummyCache()
        child = DummyNode(parent=cache.root_node, node_id=1)
        child.session_ids = {"active"}
        child.stale_session_ids = {"stale"}
        new_node = DummyNode(parent=cache.root_node, node_id=2)

        clone_session_membership_for_split(cache, new_node, child)

        self.assertEqual(new_node.session_ids, {"active"})
        self.assertEqual(new_node.stale_session_ids, {"stale"})

    def test_clear_session_metadata_removes_active_and_stale_membership(self):
        cache = DummyCache()
        node = DummyNode(parent=cache.root_node, node_id=1)
        node.session_ids = {"sess-1"}
        node.stale_session_ids = {"sess-2"}
        registry = cache.session_to_nodes = {"sess-1": weakref.WeakSet([node]), "sess-2": weakref.WeakSet([node])}

        cleared = clear_session_metadata(cache, "sess-1")

        self.assertEqual(cleared, 1)
        self.assertIsNone(node.session_ids)
        self.assertEqual(node.stale_session_ids, {"sess-2"})
        self.assertNotIn("sess-1", registry)


# ===================================================================
# Aging-aware sort tests
# ===================================================================

def _make_aging_req(rid, prefix_len, session_id=None, enqueue_time=None):
    """Create a minimal request for aging sort tests."""
    req = types.SimpleNamespace()
    req.rid = rid
    req.prefix_indices = list(range(prefix_len))
    req.session_id = session_id
    if enqueue_time is not None:
        req._kvcached_enqueue_time = enqueue_time
    return req


class AgingAwareSortTests(unittest.TestCase):
    """Tests for _aging_aware_sort."""

    def setUp(self):
        self.cache = DummyCache()

    def test_pure_lpm_when_no_wait(self):
        """With zero wait time, sort order equals pure LPM (longest prefix first)."""
        now = time.monotonic()
        r1 = _make_aging_req("r1", 100, enqueue_time=now)
        r2 = _make_aging_req("r2", 200, enqueue_time=now)
        r3 = _make_aging_req("r3", 50, enqueue_time=now)
        queue = [r1, r2, r3]

        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)

        self.assertEqual([r.rid for r in queue], ["r2", "r1", "r3"])

    def test_long_wait_overtakes_high_prefix(self):
        """A request waiting long enough should overtake a fresh high-prefix request."""
        now = time.monotonic()
        # r1: high prefix, just arrived
        r1 = _make_aging_req("r1", 1000, enqueue_time=now)
        # r2: low prefix, waiting for a long time (3 * tau)
        r2 = _make_aging_req("r2", 100, enqueue_time=now - 90.0)
        queue = [r1, r2]

        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)

        # r2 bonus ≈ 0.8 * 1000 * (1 - exp(-90/30)) ≈ 800 * 0.950 ≈ 760
        # r2 effective ≈ 100 + 760 = 860; r1 effective = 1000
        # With 90s wait (3*tau), r2 should still not quite beat r1
        # But at 5*tau (150s), bonus ≈ 800 * 0.993 ≈ 794, effective ≈ 894
        # Let's use a longer wait to guarantee overtake
        r2._kvcached_enqueue_time = now - 300.0
        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)

        # bonus ≈ 800 * (1 - exp(-10)) ≈ 800; effective ≈ 900 vs 1000
        # Still not enough with gamma=0.8. Use gamma=1.0 for clear overtake.
        r2._kvcached_enqueue_time = now - 300.0
        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=1.0, beta=0.5)

        # bonus ≈ 1000 * ~1.0 = 1000; effective ≈ 1100 > 1000
        self.assertEqual(queue[0].rid, "r2")


class SemanticContinuationPriorityTests(unittest.TestCase):
    """PL-private continuation locality is applied only inside the CMM."""

    def setUp(self):
        self.cache = DummyCache()

    def test_exact_then_provisional_then_native_then_cold(self):
        self.cache._kvcached_ame_semantic_protection_set = {"exact": object()}
        self.cache._kvcached_ame_semantic_provisional_set = {"provisional": object()}
        self.cache._kvcached_session_protection_set = {"native": object()}
        queue = [
            _make_aging_req("cold", 100, session_id="cold"),
            _make_aging_req("native", 1, session_id="native"),
            _make_aging_req("exact", 1, session_id="exact"),
            _make_aging_req("provisional", 1, session_id="provisional"),
        ]
        with mock_patch.dict(os.environ, {"KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY": "true"}):
            _semantic_lpm_sort(queue, self.cache)
        self.assertEqual(
            [req.rid for req in queue], ["exact", "provisional", "native", "cold"]
        )

    def test_disabled_preserves_lpm_order(self):
        self.cache._kvcached_ame_semantic_protection_set = {"exact": object()}
        queue = [
            _make_aging_req("cold", 100, session_id="cold"),
            _make_aging_req("exact", 1, session_id="exact"),
        ]
        with mock_patch.dict(os.environ, {"KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY": "false"}):
            _semantic_lpm_sort(queue, self.cache)
        self.assertEqual([req.rid for req in queue], ["cold", "exact"])

    def test_semantics_never_promotes_a_paused_session_over_runnable_work(self):
        self.cache._kvcached_ame_semantic_protection_set = {"exact": object()}
        self.cache._kvcached_admission_paused = {"exact": None}
        queue = [
            _make_aging_req("exact", 100, session_id="exact"),
            _make_aging_req("cold", 1, session_id="cold"),
        ]
        with mock_patch.dict(
            os.environ,
            {
                "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
                "KVCACHED_SGLANG_SCHEDULE_SEMANTIC_PRIORITY": "true",
            },
        ):
            _semantic_lpm_sort(queue, self.cache)
        self.assertEqual([req.rid for req in queue], ["cold", "exact"])

    def test_session_aware_tau_slows_aging(self):
        """An established session (high request_count) should age slower."""
        now = time.monotonic()
        wait = 60.0  # 2 * tau_base

        # r1: new session (request_count=0), waiting
        r1 = _make_aging_req("r1", 100, session_id="new_sess", enqueue_time=now - wait)
        # r2: established session (request_count=10), same wait and prefix
        r2 = _make_aging_req("r2", 100, session_id="old_sess", enqueue_time=now - wait)

        # Set up session stats: old_sess has 10 turns
        stats = get_session_stats(self.cache, "old_sess")
        stats.request_count = 10

        queue = [r2, r1]  # put r2 first to verify r1 gets sorted before
        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)

        # r1 (new session): tau_eff = 30
        # r2 (old session): tau_eff = 30 * (1 + 0.5 * ln(11)) ≈ 30 * 1.70 = 51
        # r1 bonus = A * (1 - exp(-60/30)) = A * 0.865
        # r2 bonus = A * (1 - exp(-60/51)) = A * 0.691
        # r1 should be ranked higher (more bonus)
        self.assertEqual(queue[0].rid, "r1")

    def test_deprioritized_always_last(self):
        """Deprioritized requests stay at the end regardless of aging."""
        now = time.monotonic()
        r1 = _make_aging_req("r1", 500, enqueue_time=now - 300.0)  # long wait
        r2 = _make_aging_req("r2", 100, enqueue_time=now)
        queue = [r1, r2]

        _aging_aware_sort(
            queue, {"r1"}, self.cache, tau=30.0, gamma=0.8, beta=0.5
        )

        self.assertEqual(queue[-1].rid, "r1")

    def test_zero_max_prefix_no_bonus(self):
        """When all requests have zero prefix, no bonus is applied (graceful)."""
        now = time.monotonic()
        r1 = _make_aging_req("r1", 0, enqueue_time=now - 100.0)
        r2 = _make_aging_req("r2", 0, enqueue_time=now)
        queue = [r1, r2]

        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)

        # amplitude = 0.8 * 0 = 0, no aging bonus, both effective = 0
        # Stable sort should preserve original order
        self.assertEqual([r.rid for r in queue], ["r1", "r2"])

    def test_bonus_is_bounded(self):
        """Aging bonus should never exceed amplitude (gamma * max_prefix).

        With gamma=0.8, a request's effective prefix is at most:
        own_prefix + 0.8 * max_prefix_in_queue.  So a fresh request with
        prefix P beats an infinitely-waiting request with prefix Q when
        P > Q + 0.8 * P, i.e. P > 5 * Q.
        """
        now = time.monotonic()
        r1 = _make_aging_req("r1", 1000, enqueue_time=now - 99999.0)  # extreme wait
        # r2 prefix must be > 5*1000 = 5000 to guarantee it beats r1
        r2 = _make_aging_req("r2", 5001, enqueue_time=now)
        queue = [r1, r2]
        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)
        self.assertEqual(queue[0].rid, "r2")

    def test_enqueue_time_not_set_defaults_to_now(self):
        """Requests without _kvcached_enqueue_time get zero bonus."""
        r1 = _make_aging_req("r1", 100)  # no enqueue_time
        r2 = _make_aging_req("r2", 200)
        queue = [r1, r2]

        _aging_aware_sort(queue, set(), self.cache, tau=30.0, gamma=0.8, beta=0.5)

        # No wait → no bonus → pure LPM
        self.assertEqual(queue[0].rid, "r2")


class AdmissionChurnAndBackupRegressionTests(unittest.TestCase):
    def setUp(self):
        self.cache = DummyCache()

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "1024",
            "KVCACHED_SGLANG_ADMISSION_ACTIVE_MAX": "256",
        },
    )
    def test_device_eviction_updates_resident_hint_and_resumes_warm_session(self):
        from kvcached.integration.sglang.session_admission_controller import (
            notify_session_node_device_evicted,
        )

        self.cache.token_to_kv_pool_allocator._available = 1500
        self.cache.token_to_kv_pool_allocator.size = 1500
        self.cache._kvcached_admission_state = {
            "cold": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_total_tokens=12000,
                last_input_len=12000,
                resident_hint_tokens=12000,
                last_completion_time=90.0,
                paused_since=95.0,
            ),
            "warm": SessionAdmissionState(
                status=STATUS_PAUSED,
                inflight_count=1,
                last_total_tokens=8000,
                last_input_len=8000,
                resident_hint_tokens=8000,
                last_completion_time=90.0,
                paused_since=95.0,
            ),
        }
        self.cache._kvcached_admission_paused = {"cold": None, "warm": None}

        cold_node = types.SimpleNamespace(
            key=list(range(12000)),
            value=list(range(12000)),
            session_ids={"cold"},
        )
        notify_session_node_device_evicted(self.cache, cold_node)
        self.assertEqual(
            self.cache._kvcached_admission_state["cold"].resident_hint_tokens,
            0,
        )

        resumed = _greedy_resume(self.cache)
        self.assertEqual(resumed, 1)
        self.assertFalse(is_session_paused(self.cache, "warm"))
        self.assertTrue(is_session_paused(self.cache, "cold"))

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_transient_batch_no_token_does_not_pause_active_session(self):
        self.cache.token_to_kv_pool_allocator._available = 1000
        self.cache.token_to_kv_pool_allocator.size = 1000

        class SchedulePolicy:
            pass

        class CacheAwarePolicy:
            LPM = "lpm"

        class PrefillAdder:
            def __init__(self, tree_cache, running_reqs):
                self.tree_cache = tree_cache
                self.can_run_list = []
                self.running_batch = types.SimpleNamespace(reqs=running_reqs)
                self.new_token_ratio = 1.0

            def add_one_req(self, req, has_chunked_req, truncation_align_size=None):
                return types.SimpleNamespace(name="NO_TOKEN")

            def _get_running_request_total_token_offset(self, req):
                return 0

        module = types.SimpleNamespace(
            SchedulePolicy=SchedulePolicy,
            CacheAwarePolicy=CacheAwarePolicy,
            PrefillAdder=PrefillAdder,
            CLIP_MAX_NEW_TOKENS=4096,
        )
        self.assertTrue(SessionSchedulePolicyPatch()._do_patch(module))
        req = types.SimpleNamespace(
            session_id="session-a",
            extend_input_len=64,
            sampling_params=types.SimpleNamespace(max_new_tokens=32),
        )
        self.assertFalse(update_admission_on_arrival(self.cache, req.session_id, 64))

        # Busy engine (running_batch non-empty) and demand (96) < capacity (1000):
        # transient saturation must NOT demote the active session to PAUSED.
        result = PrefillAdder(self.cache, [object()]).add_one_req(req, False, None)
        self.assertEqual(result.name, "NO_TOKEN")
        self.assertFalse(is_session_paused(self.cache, req.session_id))

        # Empty engine (running_batch empty, can_run_list empty): genuine stall pauses.
        result2 = PrefillAdder(self.cache, []).add_one_req(req, False, None)
        self.assertEqual(result2.name, "NO_TOKEN")
        self.assertTrue(is_session_paused(self.cache, req.session_id))

    def test_write_backup_tp_retries_once_after_host_evict(self):
        import torch
        from kvcached.integration.sglang.hiradix_cache_patches import (
            _write_backup_tp,
        )

        class _Node:
            def __init__(self, **kw):
                self.__dict__.update(kw)

        root = _Node(children={}, backuped=True, value=None, host_value=None)
        evictable = _Node(
            id=1,
            key=list(range(8)),
            value=None,
            host_value=torch.arange(8, dtype=torch.int64),
            host_ref_counter=0,
            children={},
            parent=root,
            backuped=True,
        )
        root.children[0] = evictable
        target = _Node(
            id=2,
            key=list(range(8, 16)),
            value=torch.arange(8, dtype=torch.int64),
            host_value=None,
            host_ref_counter=0,
            children={},
            parent=root,
            backuped=False,
        )

        class DummyHostPool:
            def __init__(self):
                self.free_tokens = 0

            def alloc(self, n):
                if self.free_tokens < n:
                    return None
                self.free_tokens -= n
                return torch.arange(n, dtype=torch.int64)

            def free(self, idx):
                self.free_tokens += len(idx)

        host_pool = DummyHostPool()
        cc = types.SimpleNamespace(
            mem_pool_host=host_pool,
            write_queue=[],
            start_writing=lambda: None,
            evict_host=lambda hv: host_pool.free(hv) or len(hv),
        )
        cache = types.SimpleNamespace(
            tp_group=None,
            tp_world_size=1,
            root_node=root,
            cache_controller=cc,
            ongoing_write_through={},
            evictable_host_leaves={evictable},
            get_child_key_fn=lambda k: k[0],
            _update_host_leaf_status=lambda n: None,
            inc_lock_ref=lambda n: 0,
        )

        backed = _write_backup_tp(cache, target, write_back=False)
        self.assertEqual(backed, 8)
        self.assertIsNotNone(target.host_value)
        self.assertIsNone(evictable.host_value)

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_paused_requests_skip_prefix_match_and_init_next_round_input(self):
        self.cache.token_to_kv_pool_allocator._available = 100
        self.cache.token_to_kv_pool_allocator.size = 100

        computed_rids = []
        init_calls = []

        class Req:
            def __init__(self, rid, session_id, prefix_len):
                self.rid = rid
                self.session_id = session_id
                self.prefix_indices = list(range(prefix_len))

            def init_next_round_input(self, tree_cache=None):
                init_calls.append(self.rid)

        class SchedulePolicy:
            def __init__(self, tree_cache):
                self.policy = "session"
                self.tree_cache = tree_cache

            def calc_priority(self, waiting_queue, running_batch=None):
                return False

            def _compute_prefix_matches(self, waiting_queue, policy):
                for r in waiting_queue:
                    computed_rids.append(r.rid)
                return set()

            @staticmethod
            def _sort_by_longest_prefix(waiting_queue, deprioritized):
                waiting_queue.sort(key=lambda r: -len(r.prefix_indices))

        class CacheAwarePolicy:
            LPM = "lpm"

        module = types.SimpleNamespace(
            SchedulePolicy=SchedulePolicy,
            CacheAwarePolicy=CacheAwarePolicy,
            PrefillAdder=None,
            Req=Req,
            CLIP_MAX_NEW_TOKENS=4096,
        )
        self.assertTrue(SessionSchedulePolicyPatch()._do_patch(module))

        # Admit s-active (80/100 tokens), pause s-paused (50 tokens > 20 left).
        self.assertFalse(update_admission_on_arrival(self.cache, "s-active", 80))
        self.assertTrue(update_admission_on_arrival(self.cache, "s-paused", 50))

        r_paused = Req("r-paused", "s-paused", 90)
        r_active = Req("r-active", "s-active", 40)
        queue = [r_paused, r_active]

        policy = SchedulePolicy(self.cache)
        policy.calc_priority(queue)
        self.assertEqual([r.rid for r in queue], ["r-active", "r-paused"])
        self.assertEqual(computed_rids, ["r-active"])

        # All-active queue (zero paused sessions): LPM sort MUST still write back
        # into waiting_queue in place.
        r_active_long = Req("r-active-long", "s-active", 95)
        active_only = [r_active, r_active_long]
        policy.calc_priority(active_only)
        self.assertEqual([r.rid for r in active_only], ["r-active-long", "r-active"])

        # All-paused queue: zero prefix computations.
        computed_rids.clear()
        only_paused = [r_paused]
        policy.calc_priority(only_paused)
        self.assertEqual(computed_rids, [])

        # Req.init_next_round_input skips paused session when tree_cache is passed.
        r_paused.init_next_round_input(self.cache)
        r_active.init_next_round_input(self.cache)
        self.assertEqual(init_calls, ["r-active"])

    @mock_patch.dict(
        os.environ,
        {
            "KVCACHED_SGLANG_ADMISSION_ENABLE": "true",
            "KVCACHED_SGLANG_ADMISSION_BUFFER_PER_SESSION": "0",
        },
    )
    def test_ignore_eos_peak_exceeding_gpu_capacity_defers_before_commit(self):
        class PrefillAdder:
            def __init__(self, tree_cache):
                self.tree_cache = tree_cache
                self.can_run_list = []
                self.page_size = 1
                self.rem_total_token_offset = 0
                self.new_token_ratio = 0.2

            def add_one_req(self, req, has_chunked_req, truncation_align_size=None):
                self.can_run_list.append(req)
                return "CONTINUE"

            def _get_running_request_total_token_offset(self, req):
                return 0

        class SchedulePolicy:
            pass

        class CacheAwarePolicy:
            LPM = "lpm"

        module = types.SimpleNamespace(
            SchedulePolicy=SchedulePolicy,
            CacheAwarePolicy=CacheAwarePolicy,
            PrefillAdder=PrefillAdder,
            Req=None,
            CLIP_MAX_NEW_TOKENS=4096,
        )
        self.assertTrue(SessionSchedulePolicyPatch()._do_patch(module))

        # Pool GPU capacity is 100 tokens. A request with 85 cached prefix +
        # 5 extend + 15 guaranteed ignore_eos output = 106 peak tokens (> 100)
        # must be deferred via capacity pressure before committing to can_run_list.
        self.cache.token_to_kv_pool_allocator._available = 100
        self.cache.token_to_kv_pool_allocator.size = 100
        import torch

        # Empty torch.Tensor prefix_indices must not raise bool(Tensor) RuntimeError.
        self.assertFalse(update_admission_on_arrival(self.cache, "s-small", 10))
        req_empty_prefix = types.SimpleNamespace(
            session_id="s-small",
            prefix_indices=torch.empty(0, dtype=torch.long),
            extend_input_len=10,
            output_ids=[],
            sampling_params=types.SimpleNamespace(ignore_eos=True, max_new_tokens=10),
        )
        adder_ok = PrefillAdder(self.cache)
        self.assertEqual(adder_ok.add_one_req(req_empty_prefix, False), "CONTINUE")

        self.assertFalse(update_admission_on_arrival(self.cache, "s-big", 90))
        req = types.SimpleNamespace(
            session_id="s-big",
            prefix_indices=torch.arange(85, dtype=torch.long),
            extend_input_len=5,
            output_ids=[],
            sampling_params=types.SimpleNamespace(ignore_eos=True, max_new_tokens=15),
        )
        adder = PrefillAdder(self.cache)
        res = adder.add_one_req(req, False)
        self.assertEqual(str(getattr(res, "name", res)), "NO_TOKEN")
        self.assertEqual(adder.can_run_list, [])
        self.assertTrue(is_session_paused(self.cache, "s-big"))
        pressure = admission_capacity_pressure(self.cache)
        self.assertGreater(pressure["minimum_additional_capacity_tokens"], 0)


if __name__ == "__main__":
    unittest.main()
