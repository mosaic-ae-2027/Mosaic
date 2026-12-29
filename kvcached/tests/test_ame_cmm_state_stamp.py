import types

import pytest

from kvcached.integration.sglang import ame_cmm_state_stamp as stamps
from kvcached.integration.sglang.feature_flags import (
    FEATURE_AME_STATE_STAMP,
    FEATURE_ELASTIC_MEMORY,
    get_enabled_features,
    reset_feature_cache,
)
from kvcached.integration.sglang.shrink_planner import (
    PlannedReclaimStateGroup,
    ShrinkReclaimPreview,
)


class FakeNode:
    def __init__(
        self,
        name,
        tokens=0,
        *,
        host_tokens=0,
        lock_ref=0,
        session_ids=(),
        stale_session_ids=(),
    ):
        self.name = name
        self.key = list(range(tokens))
        self.value = list(range(tokens)) if tokens else None
        self.host_value = list(range(host_tokens)) if host_tokens else None
        self.lock_ref = lock_ref
        self.session_ids = set(session_ids)
        self.stale_session_ids = set(stale_session_ids)
        self.children = {}


class FakePageAllocator:
    page_size = 100

    def __init__(self):
        self.mem_info_tracker = types.SimpleNamespace(ipc_name="fake-state-stamp")


class FakeAllocator:
    num_layers = 2
    num_kv_buffers = 2
    block_mem_size = 10
    mem_size = 100
    target_num_blocks = None
    in_shrink = False

    def __init__(self):
        self.page_allocator = FakePageAllocator()

    def get_mapped_memory_size(self):
        return 400

    def _get_num_alloced_blocks(self):
        return 20

    def available_size(self):
        return 10


class FakeTree:
    def __init__(self):
        root = FakeNode("root")
        self.shared = FakeNode(
            "shared", 4, host_tokens=4, lock_ref=1, session_ids=("s1", "s2")
        )
        self.first = FakeNode("first", 3, session_ids=("s1",))
        self.second = FakeNode("second", 5, session_ids=("s2",))
        root.children = {
            "shared": self.shared,
            "first": self.first,
            "second": self.second,
        }
        self.root_node = root
        self.session_to_nodes = {
            "s2": {self.shared, self.second},
            "s1": {self.shared, self.first},
        }
        self.evictable_leaves = {self.first, self.second}
        self._kvcached_admission_state = {
            "s1": types.SimpleNamespace(status=1, inflight_count=1),
            "s2": types.SimpleNamespace(status=2, inflight_count=1),
        }
        self._kvcached_admission_paused = {"s2": None}
        self.token_to_kv_pool_allocator = types.SimpleNamespace(
            kvcached_allocator=FakeAllocator()
        )

    def evictable_size(self):
        return 8

    def protected_size(self):
        return 4


def _req(rid, session_id, tokens, bound):
    return types.SimpleNamespace(
        rid=rid,
        session_id=session_id,
        origin_input_ids=list(range(tokens)),
        sampling_params=types.SimpleNamespace(max_new_tokens=bound),
    )


def _scheduler():
    tree = FakeTree()
    running = _req("run-1", "s1", 7, 2)
    waiting = _req("wait-1", "s2", 11, 3)
    return types.SimpleNamespace(
        tree_cache=tree,
        token_to_kv_pool_allocator=tree.token_to_kv_pool_allocator,
        running_batch=types.SimpleNamespace(reqs=[running]),
        waiting_queue=[waiting],
    )


def _wait_terminal(capture_id: str):
    return stamps.wait_cmm_state_terminal(
        "fake-state-stamp",
        capture_id=capture_id,
        component_instance_id="llm:child:kv",
        timeout_s=2.0,
    )


@pytest.fixture(autouse=True)
def _fake_external_state(monkeypatch):
    monkeypatch.setattr(
        stamps,
        "get_kv_cache_limit",
        lambda _ipc: types.SimpleNamespace(
            total_size=400,
            used_size=300,
            prealloc_size=0,
        ),
    )
    monkeypatch.setattr(stamps, "read_budget_terminal", lambda _ipc: None)


def test_shared_prefix_is_counted_once_physically_but_visible_to_both_sessions():
    state = stamps.materialize_cmm_physical_state(_scheduler(), "llm:child:kv")
    sessions = {item["resource_scope_id"]: item for item in state["sessions"]}

    assert state["memory"]["session_attributed_unique_resident_tokens"] == 12
    assert state["memory"]["logical_session_resident_path_tokens"] == 16
    assert state["memory"]["cross_session_shared_unique_resident_tokens"] == 4
    assert state["memory"]["unattributed_allocated_token_blocks"] == 8
    assert sessions["s1"]["exclusive_resident_tokens"] == 3
    assert sessions["s1"]["shared_resident_tokens"] == 4
    assert sessions["s2"]["exclusive_resident_tokens"] == 5
    assert sessions["s2"]["shared_resident_tokens"] == 4
    assert sessions["s1"]["locked_tokens"] == 4
    assert sessions["s2"]["locked_tokens"] == 4
    assert state["pending_requests"][0]["admission_demand_tokens"] == 14
    assert state["running_requests"][0]["admission_demand_tokens"] == 0
    assert sessions["s2"]["admission_state"] == "PAUSED"
    assert state["pending_requests"][0]["admission_result"] == (
        "CMM_SESSION_PAUSED"
    )
    assert state["memory"]["observed_unique_evictable_leaf_tokens"] == 8
    assert state["memory"]["observed_unique_locked_tokens"] == 4
    assert state["physical_accounting"]["consistent"] is True
    assert state["side_effects"] is False


def test_pending_admission_demand_uses_prefix_aware_incremental_extent():
    req = _req("wait-prefix", "s2", 20_000, 16_384)
    req.extend_input_len = 513
    req.output_ids = list(range(100))

    row = stamps._request_row(
        req,
        waiting=True,
        paused=set(),
        page_size=128,
    )

    # ceil(513 / 128) * 128 + min(16,384 - 100, 4,096)
    assert row["admission_demand_tokens"] == 4_736


def test_native_waiting_relief_frontier_prices_only_memory_limited_roots():
    scheduler = types.SimpleNamespace(
        new_token_ratio=0.5,
        get_num_allocatable_reqs=lambda _running: 3,
    )
    state = {
        "queue": {
            "running_count": 1,
            "running_batch_is_full": True,
        },
        "memory": {
            "available_token_blocks": 10,
            "evictable_token_blocks": 0,
        },
        "running_requests": [
            {"remaining_generation_bound_tokens": 5},
        ],
        "pending_requests": [
            {
                "admission_result": "WAITING_QUEUE_UNCLASSIFIED",
                "admission_prompt_demand_tokens": 6,
                "remaining_generation_bound_tokens": 4,
            }
            for _ in range(3)
        ],
    }

    frontier = stamps._native_waiting_capacity_relief_frontier(
        scheduler, state
    )

    # Native prompt and total-reservation inequalities require respectively
    # 1, 9, and 17 additional tokens for the first three anonymous roots.
    assert frontier["points"] == (
        {
            "additional_capacity_tokens": 1,
            "additional_admissible_session_count": 1,
        },
        {
            "additional_capacity_tokens": 9,
            "additional_admissible_session_count": 2,
        },
        {
            "additional_capacity_tokens": 17,
            "additional_admissible_session_count": 3,
        },
    )


def test_native_waiting_relief_ignores_request_slot_limited_queue():
    scheduler = types.SimpleNamespace(
        get_num_allocatable_reqs=lambda _running: 0,
    )
    state = {
        "queue": {
            "running_count": 4,
            "running_batch_is_full": True,
        },
        "memory": {
            "available_token_blocks": 1,
            "evictable_token_blocks": 0,
        },
        "running_requests": [],
        "pending_requests": [
            {
                "admission_result": "WAITING_QUEUE_UNCLASSIFIED",
                "admission_prompt_demand_tokens": 10,
                "remaining_generation_bound_tokens": 0,
            }
        ],
    }

    frontier = stamps._native_waiting_capacity_relief_frontier(
        scheduler, state
    )

    assert frontier["points"] == ()


def test_detached_registry_node_is_diagnostic_not_physical_residency():
    scheduler = _scheduler()
    detached = FakeNode("already-evicted", 17, session_ids=("s1",))
    scheduler.tree_cache.session_to_nodes["s1"].add(detached)

    state = stamps.materialize_cmm_physical_state(scheduler, "llm:child:kv")
    sessions = {item["resource_scope_id"]: item for item in state["sessions"]}

    assert sessions["s1"]["detached_tracked_node_count"] == 1
    assert sessions["s1"]["tracked_node_count"] == 2
    assert sessions["s1"]["exclusive_resident_tokens"] == 3
    assert state["memory"]["session_attributed_unique_resident_tokens"] == 12
    assert state["physical_accounting"]["consistent"] is True


def test_generations_change_only_with_their_owned_state_class():
    scheduler = _scheduler()
    tracker = stamps.CMMStateStampTracker()
    first = tracker.observe(
        scheduler, component_instance_id="llm:child:kv", capture_id="capture-1"
    )
    repeated = tracker.observe(
        scheduler, component_instance_id="llm:child:kv", capture_id="capture-2"
    )
    assert repeated["state_sequence"] == first["state_sequence"]
    assert repeated["memory_epoch"] == first["memory_epoch"]
    assert repeated["reservation_generation"] == first["reservation_generation"]

    scheduler.waiting_queue.append(_req("wait-2", "s1", 4, 1))
    queue_change = tracker.observe(
        scheduler, component_instance_id="llm:child:kv", capture_id="capture-3"
    )
    assert queue_change["reservation_generation"] == (
        repeated["reservation_generation"] + 1
    )
    assert queue_change["memory_epoch"] == repeated["memory_epoch"]
    assert queue_change["state_sequence"] == repeated["state_sequence"] + 1

    scheduler.tree_cache.first.value.append(3)
    memory_change = tracker.observe(
        scheduler, component_instance_id="llm:child:kv", capture_id="capture-4"
    )
    assert memory_change["memory_epoch"] == queue_change["memory_epoch"] + 1
    assert memory_change["reservation_generation"] == queue_change[
        "reservation_generation"
    ]
    assert memory_change["actuation"] is None
    assert memory_change["coherent_scheduler_safe_point"] is True


def test_missing_kvcached_allocator_fails_closed():
    scheduler = types.SimpleNamespace(
        tree_cache=types.SimpleNamespace(),
        token_to_kv_pool_allocator=types.SimpleNamespace(),
    )
    with pytest.raises(stamps.AMECMMStateStampError, match="unavailable"):
        stamps.materialize_cmm_physical_state(scheduler, "llm:child:kv")


def test_negative_reported_counter_is_observed_but_fails_physical_invariant():
    scheduler = _scheduler()
    scheduler.tree_cache.evictable_size = lambda: -7

    stamp = stamps.observe_cmm_state_stamp(
        scheduler,
        component_instance_id="llm:child:kv",
        capture_id="negative-counter",
    )

    assert stamp["physical_state"]["memory"]["evictable_token_blocks"] == -7
    assert stamp["physical_accounting_consistent"] is False
    assert stamp["physical_state"]["physical_accounting"]["invariants"][
        "reported_evictable_nonnegative"
    ] is False


def test_native_admission_pressure_is_lowered_to_opaque_service_floor():
    scheduler = _scheduler()
    scheduler.running_batch.reqs.clear()
    scheduler.waiting_queue = [_req("small-wait", "s2", 1, 0)]
    # Reproduce the live failure: the component-local logical budget reports
    # ample headroom, while the native physical guard observed a smaller
    # realizable capacity. The service floor must use the rejection's exact
    # physical evidence rather than recomputing shortage from this value.
    scheduler.token_to_kv_pool_allocator.logical_available_size = lambda: 100
    # This private record is produced only after the native PrefillAdder
    # rejects a concrete request.  The GMM receives an opaque byte floor, not
    # the request/session identity or its token demand.
    scheduler.tree_cache._kvcached_admission_capacity_pressure = {
        "s2": {
            "demand_tokens": 30,
            "observed_capacity_tokens": 18,
            "observed_at_monotonic_ns": 1,
        }
    }

    state = stamps.materialize_cmm_physical_state(
        scheduler, "llm:child:kv"
    )

    assert state["queue"]["pending_count"] == 1
    assert state["service_progress"]["status"] == "PROGRESS_BLOCKED"
    assert state["service_progress"]["minimum_service_budget_bytes"] > 400
    assert state["service_progress"]["capacity_shortfall_bytes"] == (
        state["service_progress"]["minimum_service_budget_bytes"] - 400
    )
    assert state["service_progress"]["component_native_units_exposed"] is False


def test_admission_relief_frontier_is_lowered_to_private_byte_breakpoints(
    monkeypatch,
):
    scheduler = _scheduler()
    monkeypatch.setattr(
        stamps,
        "admission_capacity_pressure",
        lambda _cache: {"minimum_additional_capacity_tokens": 0},
    )
    monkeypatch.setattr(
        stamps,
        "admission_capacity_relief_frontier",
        lambda _cache: {
            "baseline_admissible_session_count": 0,
            "live_paused_session_count": 3,
            "available_active_slots": 7,
            "points": (
                {
                    "additional_capacity_tokens": 1,
                    "additional_admissible_session_count": 1,
                },
                {
                    "additional_capacity_tokens": 11,
                    "additional_admissible_session_count": 3,
                },
            ),
            "complete": True,
        },
    )

    state = stamps.materialize_cmm_physical_state(
        scheduler, "llm:child:kv"
    )

    frontier = state["service_progress"]["admission_relief_frontier"]
    # Fake geometry has 10 tokens per 400-byte page group.  Breakpoints are
    # rounded upward to byte-aligned CMM budgets before leaving the scheduler.
    assert frontier["points"] == [
        {
            "target_budget_bytes": 800,
            "additional_admissible_root_count": 1,
        },
        {
            "target_budget_bytes": 1_200,
            "additional_admissible_root_count": 3,
        },
    ]
    assert frontier["live_paused_root_count"] == 3
    assert frontier["raw_root_ids_exposed"] is False
    assert frontier["component_native_units_exposed"] is False
    assert state["service_progress"]["minimum_service_budget_bytes"] == 800
    assert state["service_progress"]["capacity_shortfall_bytes"] == 400


def test_candidate_preview_separates_public_phys_from_private_scope_join():
    scheduler = _scheduler()
    scheduler.token_to_kv_pool_allocator.kvcached_allocator.mem_size = 200
    node = scheduler.tree_cache.first
    preview = ShrinkReclaimPreview(
        status="EXACT_EVICTABLE_ONLY",
        target_num_pages=1,
        current_inuse_pages=2,
        requested_reclaim_pages=1,
        feasible_reclaim_pages=1,
        selected_page_ids=(7,),
        state_groups=(
            PlannedReclaimStateGroup(
                state_group_digest="group-digest",
                root_node=node,
                nodes=(node,),
                physically_unique_tokens=3,
                resource_scope_ids=("s1", "s2"),
                attributed_unique_tokens=3,
            ),
        ),
        complete_scan=True,
    )
    scheduler.tree_cache._kvcached_preview_pages_for_shrink = (
        lambda target_pages: preview
    )

    stamp = stamps.observe_cmm_state_stamp(
        scheduler,
        component_instance_id="llm:child:kv",
        capture_id="with-candidate-preview",
        candidate_target_budget_bytes=(400,),
    )

    record = stamp["candidate_shrink_previews"][0]
    assert record["target_num_pages"] == 1
    assert record["public_phys"]["displaced_unique_tokens"] == 3
    assert "resource_scope_ids" not in record["public_phys"]
    assert "state_group_digest" not in record["public_phys"]
    assert len(record["private_groups"]) == 1
    private = record["private_groups"][0]
    assert private["state_group_digest"] != "group-digest"
    assert private["physically_unique_tokens"] == 3
    assert private["resource_scope_ids"] == ["s1", "s2"]
    assert private["unattributed"] is False
    assert private["attributed_unique_tokens"] == 3
    assert private["vacated_unique_tokens"] == 0
    assert private["unknown_unique_tokens"] == 0
    assert private["ownership_provenance"] == "COMPLETE_ATTRIBUTED"
    assert private["conservative_disposition"] == "DISCARD"
    assert record["source_state_digest"] == stamp["physical_state_digest"]
    assert record["actuation"] is None


def test_online_preview_budget_bounds_scheduler_scans_and_spans_scale(
    monkeypatch,
):
    monkeypatch.setenv("KVCACHED_AME_MAX_SHRINK_PREVIEWS_PER_STAMP", "2")
    monkeypatch.setattr(
        stamps,
        "get_kv_cache_limit",
        lambda _ipc: types.SimpleNamespace(
            total_size=1_600,
            used_size=300,
            prealloc_size=0,
        ),
    )
    scheduler = _scheduler()
    scheduler.token_to_kv_pool_allocator.kvcached_allocator.mem_size = 400
    previewed_pages = []

    def preview(target_pages):
        previewed_pages.append(target_pages)
        return ShrinkReclaimPreview(
            status="EXACT_EVICTABLE_ONLY",
            target_num_pages=target_pages,
            current_inuse_pages=4,
            requested_reclaim_pages=4 - target_pages,
            feasible_reclaim_pages=4 - target_pages,
            complete_scan=True,
        )

    scheduler.tree_cache._kvcached_preview_pages_for_shrink = preview
    stamp = stamps.observe_cmm_state_stamp(
        scheduler,
        component_instance_id="llm:child:kv",
        capture_id="bounded-candidate-preview",
        candidate_target_budget_bytes=(400, 800, 1_200, 1_600, 2_000),
    )

    rows = {
        row["target_budget_bytes"]: row
        for row in stamp["candidate_shrink_previews"]
    }
    # The nearest and farthest shrink targets retain both fine control and a
    # large-step escape.  Intermediate shrink work is explicitly deferred.
    assert previewed_pages == [1, 3]
    assert rows[400]["status"] in {
        "EXACT_EVICTABLE_ONLY",
        "ADMISSION_UNSAFE",
    }
    assert rows[400]["public_phys"] is not None
    assert (
        rows[400]["public_phys"]["minimum_safe_target_budget_bytes"]
        == rows[400]["public_phys"]["admission_safety"][
            "required_budget_bytes"
        ]
    )
    assert rows[800]["status"] == "CMM_PREVIEW_DEFERRED_CONTROL_BUDGET"
    assert rows[1_200]["status"] in {
        "EXACT_EVICTABLE_ONLY",
        "ADMISSION_UNSAFE",
    }
    assert rows[1_200]["public_phys"] is not None
    # Non-shrinking candidates are exact NOOPs without entering the radix
    # planner, so they do not add synchronous scheduler work.
    assert rows[1_600]["status"] == "NOOP"
    assert rows[2_000]["status"] == "NOOP"
    assert all(row["side_effects"] is False for row in rows.values())


def test_bounded_preview_reuses_complete_scan_to_expose_feasible_boundary(
    monkeypatch,
):
    monkeypatch.setenv("KVCACHED_AME_MAX_SHRINK_PREVIEWS_PER_STAMP", "2")
    monkeypatch.setattr(
        stamps,
        "get_kv_cache_limit",
        lambda _ipc: types.SimpleNamespace(
            total_size=1_600,
            used_size=300,
            prealloc_size=0,
        ),
    )
    scheduler = _scheduler()
    scheduler.token_to_kv_pool_allocator.kvcached_allocator.mem_size = 400
    node = scheduler.tree_cache.first
    group = PlannedReclaimStateGroup(
        state_group_digest="frontier-group",
        root_node=node,
        nodes=(node,),
        physically_unique_tokens=3,
        resource_scope_ids=("s1",),
        attributed_unique_tokens=3,
    )
    previewed_pages = []

    def preview(target_pages):
        previewed_pages.append(target_pages)
        if target_pages == 1:
            return ShrinkReclaimPreview(
                status="INSUFFICIENT_EVICTABLE_ONLY",
                target_num_pages=1,
                current_inuse_pages=4,
                requested_reclaim_pages=3,
                feasible_reclaim_pages=2,
                selected_page_ids=(7, 8),
                state_groups=(group,),
                requires_running_request_retraction=True,
                complete_scan=True,
            )
        return ShrinkReclaimPreview(
            status="EXACT_EVICTABLE_ONLY",
            target_num_pages=target_pages,
            current_inuse_pages=4,
            requested_reclaim_pages=4 - target_pages,
            feasible_reclaim_pages=4 - target_pages,
            selected_page_ids=(7,),
            state_groups=(group,),
            complete_scan=True,
        )

    scheduler.tree_cache._kvcached_preview_pages_for_shrink = preview
    stamp = stamps.observe_cmm_state_stamp(
        scheduler,
        component_instance_id="llm:child:kv",
        capture_id="frontier-candidate-preview",
        candidate_target_budget_bytes=(400, 800, 1_200, 1_600),
    )
    rows = {
        row["target_budget_bytes"]: row
        for row in stamp["candidate_shrink_previews"]
    }

    # One farthest discovery provides the exact physical frontier for both the
    # nearest and largest feasible intermediate target.
    assert previewed_pages == [1]
    assert rows[400]["status"] == "INSUFFICIENT_EVICTABLE_ONLY"
    assert rows[800]["status"] == "EXACT_EVICTABLE_ONLY"
    assert rows[800]["public_phys"]["physical_feasibility_projection"] == (
        "EXACT_FROM_COMPLETE_MAX_RECLAIM_SCAN"
    )
    assert rows[800]["public_phys"]["recovery_group_projection"] == (
        "CONSERVATIVE_SUPERSET"
    )
    assert rows[800]["public_phys"]["admission_safety"]["feasible"] is True
    assert rows[1_200]["status"] == "EXACT_EVICTABLE_ONLY"


def test_complete_native_shortfall_lowers_to_opaque_progress_plan(monkeypatch):
    monkeypatch.setattr(
        stamps,
        "get_kv_cache_limit",
        lambda _ipc: types.SimpleNamespace(
            total_size=1_600,
            used_size=1_200,
            prealloc_size=0,
        ),
    )
    scheduler = _scheduler()
    scheduler.token_to_kv_pool_allocator.kvcached_allocator.mem_size = 400
    node = scheduler.tree_cache.first
    preview = ShrinkReclaimPreview(
        status="INSUFFICIENT_EVICTABLE_ONLY",
        target_num_pages=2,
        current_inuse_pages=4,
        requested_reclaim_pages=2,
        feasible_reclaim_pages=1,
        selected_page_ids=(7,),
        state_groups=(
            PlannedReclaimStateGroup(
                state_group_digest="private-native-group",
                root_node=node,
                nodes=(node,),
                physically_unique_tokens=3,
                resource_scope_ids=("s1",),
                attributed_unique_tokens=3,
            ),
        ),
        requires_running_request_retraction=True,
        complete_scan=True,
    )
    scheduler.tree_cache._kvcached_preview_pages_for_shrink = (
        lambda target_pages: preview
    )

    stamp = stamps.observe_cmm_state_stamp(
        scheduler,
        component_instance_id="llm:child:kv",
        capture_id="progress-preserving-preview",
        candidate_target_budget_bytes=(800,),
    )

    record = stamp["candidate_shrink_previews"][0]
    assert record["status"] == "EXACT_PROGRESS_PRESERVING"
    public = record["public_phys"]
    assert "requires_running_request_retraction" not in public
    assert public["transition_safety"] == {
        "schema_version": "ame.component-transition-safety.v1",
        "feasible": True,
        "minimum_target_budget_bytes": 800,
        "target_budget_bytes": 800,
        "completion_guarantee": "PROGRESS_PRESERVED",
        "target_reachability": "COMPONENT_GUARANTEED",
        "component_native_state_exposed": False,
    }
    assert public["minimum_safe_target_budget_bytes"] == 800


def test_locked_shortfall_uses_scan_free_progress_fallback(monkeypatch):
    monkeypatch.setattr(
        stamps,
        "get_kv_cache_limit",
        lambda _ipc: types.SimpleNamespace(
            total_size=1_600,
            used_size=1_600,
            prealloc_size=0,
        ),
    )
    scheduler = _scheduler()
    scheduler.token_to_kv_pool_allocator.kvcached_allocator.mem_size = 400
    state = stamps.materialize_cmm_physical_state(
        scheduler, "llm:child:kv"
    )
    # Current live locks make ordinary non-disruptive admission impossible at
    # 800 bytes, while one root still fits after component-local requeue.
    state["memory"]["mandatory_service_locked_token_blocks"] = 100
    preview_calls = []

    def unexpected_scan(target_pages):
        preview_calls.append(target_pages)
        raise AssertionError("radix scan should be bypassed")

    scheduler.tree_cache._kvcached_preview_pages_for_shrink = unexpected_scan
    records = stamps._candidate_shrink_previews(
        scheduler.tree_cache,
        state,
        (800,),
    )

    assert preview_calls == []
    assert records[0]["status"] == "EXACT_PROGRESS_PRESERVING"
    assert records[0]["public_phys"]["complete_scan"] is False
    assert records[0]["public_phys"]["transition_safety"][
        "target_reachability"
    ] == "COMPONENT_GUARANTEED"


def test_component_admission_safety_is_opaque_and_rejects_unsafe_shrink():
    state = {
        "geometry": {
            "page_group_bytes": 1024,
            "tokens_per_page_group": 16,
            "token_block_bytes": 64,
        },
        "memory": {"locked_token_blocks": 100},
        "running_requests": [
            {"input_tokens": 32, "requested_generation_bound_tokens": 8}
        ],
        "pending_requests": [],
    }

    quote = stamps._component_admission_safety(
        state, target_budget_bytes=1024, source_budget_bytes=4096
    )

    assert quote["status"] == "ADMISSION_UNSAFE"
    assert quote["feasible"] is False
    assert quote["required_budget_bytes"] > quote["target_budget_bytes"]
    # The public quote contains only byte-level feasibility; native request
    # fields remain private to the CMM adapter.
    assert "input_tokens" not in quote
    assert "prefill" not in quote


def test_file_protocol_is_idempotent_component_owned_and_read_only(
    tmp_path, monkeypatch
):
    monkeypatch.setenv("KVCACHED_AME_STATE_STAMP_DIR", str(tmp_path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "llm:child:kv")
    request = stamps.commit_cmm_state_request(
        "fake-state-stamp",
        capture_id="epoch:root-1:4",
        component_instance_id="llm:child:kv",
    )
    repeated = stamps.commit_cmm_state_request(
        "fake-state-stamp",
        capture_id="epoch:root-1:4",
        component_instance_id="llm:child:kv",
    )
    assert repeated == request

    scheduler = _scheduler()
    before_waiting = list(scheduler.waiting_queue)
    served = stamps.serve_cmm_state_stamp_requests(scheduler)
    assert len(served) == 1
    assert served[0]["status"] == "OBSERVED"
    assert served[0]["state_stamp"]["actuation"] is None
    assert list(scheduler.waiting_queue) == before_waiting
    assert not stamps.serve_cmm_state_stamp_requests(scheduler)

    observed = _wait_terminal("epoch:root-1:4")
    assert observed == served[0]
    removed = stamps.cleanup_cmm_state_protocol("fake-state-stamp")
    assert removed
    assert not (
        tmp_path / "kvcached_ame_state_stamp_fake-state-stamp"
    ).exists()


def test_completed_history_does_not_starve_a_new_request(tmp_path, monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_STATE_STAMP_DIR", str(tmp_path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "llm:child:kv")
    scheduler = _scheduler()
    for index in range(32):
        stamps.commit_cmm_state_request(
            "fake-state-stamp",
            capture_id=f"a-history-{index:02d}",
            component_instance_id="llm:child:kv",
        )
        assert len(stamps.serve_cmm_state_stamp_requests(scheduler)) == 1
        _wait_terminal(f"a-history-{index:02d}")

    stamps.commit_cmm_state_request(
        "fake-state-stamp",
        capture_id="z-new-request",
        component_instance_id="llm:child:kv",
    )
    served = stamps.serve_cmm_state_stamp_requests(scheduler, max_requests=1)

    assert len(served) == 1
    assert served[0]["capture_id"] == "z-new-request"
    _wait_terminal("z-new-request")


def test_quiescent_protocol_does_not_rescan_completed_history(tmp_path, monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_STATE_STAMP_DIR", str(tmp_path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "llm:child:kv")
    scheduler = _scheduler()
    stamps.commit_cmm_state_request(
        "fake-state-stamp",
        capture_id="one-request",
        component_instance_id="llm:child:kv",
    )

    original_glob = stamps.Path.glob
    glob_calls = []

    def tracked_glob(path, pattern):
        glob_calls.append((path, pattern))
        return original_glob(path, pattern)

    monkeypatch.setattr(stamps.Path, "glob", tracked_glob)
    assert len(stamps.serve_cmm_state_stamp_requests(scheduler)) == 1
    _wait_terminal("one-request")
    # The level-triggered mmap notification makes the quiescent follow-up a
    # pure memory check.
    assert not stamps.serve_cmm_state_stamp_requests(scheduler)
    scans_after_quiescence = len(glob_calls)
    for _ in range(20):
        assert not stamps.serve_cmm_state_stamp_requests(scheduler)
    assert len(glob_calls) == scans_after_quiescence
    assert all(path.name == "pending" for path, _ in glob_calls)


def test_new_request_scan_is_independent_of_completed_history(tmp_path, monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_STATE_STAMP_DIR", str(tmp_path))
    monkeypatch.setenv("KVCACHED_AME_COMPONENT_INSTANCE_ID", "llm:child:kv")
    scheduler = _scheduler()
    for index in range(64):
        stamps.commit_cmm_state_request(
            "fake-state-stamp",
            capture_id=f"history-{index:02d}",
            component_instance_id="llm:child:kv",
        )
        assert len(stamps.serve_cmm_state_stamp_requests(scheduler)) == 1
        _wait_terminal(f"history-{index:02d}")
        assert not stamps.serve_cmm_state_stamp_requests(scheduler)

    paths = stamps.state_stamp_protocol_paths(
        "fake-state-stamp",
        capture_id="new-request",
        component_instance_id="llm:child:kv",
    )
    assert not tuple(paths["pending_directory"].glob("*.request.json"))
    assert len(tuple(paths["terminal_directory"].glob("*.terminal.json"))) == 64

    stamps.commit_cmm_state_request(
        "fake-state-stamp",
        capture_id="new-request",
        component_instance_id="llm:child:kv",
    )
    original_glob = stamps.Path.glob
    scanned_directories = []

    def tracked_glob(path, pattern):
        scanned_directories.append(path)
        return original_glob(path, pattern)

    monkeypatch.setattr(stamps.Path, "glob", tracked_glob)
    served = stamps.serve_cmm_state_stamp_requests(scheduler)
    assert len(served) == 1
    assert served[0]["capture_id"] == "new-request"
    assert scanned_directories == [paths["pending_directory"]]
    _wait_terminal("new-request")


def test_protocol_rejects_path_escape(tmp_path, monkeypatch):
    monkeypatch.setenv("KVCACHED_AME_STATE_STAMP_DIR", str(tmp_path))
    with pytest.raises(stamps.AMECMMStateStampError, match="path"):
        stamps.commit_cmm_state_request(
            "../bad",
            capture_id="capture",
            component_instance_id="llm:child:kv",
        )


def test_state_stamp_feature_is_opt_in_and_enables_allocator_dependency(monkeypatch):
    monkeypatch.setenv("KVCACHED_PATCH_FEATURES", "session")
    monkeypatch.delenv("KVCACHED_PATCH_FEATURES_EXTRA", raising=False)
    reset_feature_cache()
    assert FEATURE_AME_STATE_STAMP not in get_enabled_features()

    monkeypatch.setenv("KVCACHED_PATCH_FEATURES_EXTRA", FEATURE_AME_STATE_STAMP)
    reset_feature_cache()
    enabled = get_enabled_features()
    assert FEATURE_AME_STATE_STAMP in enabled
    assert FEATURE_ELASTIC_MEMORY in enabled
    reset_feature_cache()
