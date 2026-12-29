import json
import types

import pytest

from kvcached.integration.sglang.ame_context import (
    AME_CONTEXT_ATTR,
    AME_CONTEXT_DIGEST_ATTR,
    ame_context_digest,
)
from kvcached.integration.sglang.ame_shadow_patches import AMEShadowPrefillPatch
from kvcached.integration.sglang.ame_shadow_projection import (
    AME_SHADOW_RECORD_ATTR,
    AME_SHADOW_SINK_ATTR,
    AMEShadowProjectionError,
    LLMObservedStateTracker,
    LLMShadowPlan,
    materialize_llm_demand,
    project_candidate_feasibility,
)


MIB = 1024 * 1024
PAGE_GROUP_BYTES = 144 * MIB


def _context():
    return {
        "schema_version": "ame.request-context.v1",
        "problem_id": "opencode:instance-1",
        "root_id": "root-1",
        "continuation_id": "child-1",
        "semantic_epoch": 7,
        "parent_continuation_id": "parent",
        "join_path": ["children"],
        "root_weight": 1.0,
        "trace_id": "trace-1",
    }


def _plan_mapping():
    return {
        "schema_version": "ame.llm-shadow-plan.v1",
        "component_instance_id": "llm:qwen3-4b:kv",
        "catalog_binding_digest": "c" * 64,
        "candidates": [
            {
                "candidate_id": "LOW",
                "candidate_vector_digest": "a" * 64,
                "candidate_budget_bytes": PAGE_GROUP_BYTES,
            },
            {
                "candidate_id": "HIGH",
                "candidate_vector_digest": "b" * 64,
                "candidate_budget_bytes": 2 * PAGE_GROUP_BYTES,
            },
        ],
    }


class FakePageAllocator:
    page_size = 2 * MIB

    def get_num_inuse_pages(self):
        return 0


class FakeKVCachedAllocator:
    block_mem_size = 2048
    num_layers = 36
    num_kv_buffers = 2
    mem_size = 2 * FakePageAllocator.page_size
    target_num_blocks = None
    in_shrink = False
    full_pages = {}
    avail_pages = {}
    null_block = [0]

    def __init__(self):
        self.page_allocator = FakePageAllocator()
        self.resize_calls = 0

    def get_mapped_memory_size(self):
        return 0

    def _get_num_alloced_blocks(self):
        return 1

    def available_size(self):
        return 2047


class FakeTreeCache:
    def __init__(self):
        self.token_to_kv_pool_allocator = types.SimpleNamespace(
            kvcached_allocator=FakeKVCachedAllocator()
        )

    def evictable_size(self):
        return 0

    def protected_size(self):
        return 0


def _adder():
    tree = FakeTreeCache()
    return types.SimpleNamespace(
        tree_cache=tree,
        token_to_kv_pool_allocator=tree.token_to_kv_pool_allocator,
        running_batch=types.SimpleNamespace(reqs=[]),
        can_run_list=[],
    )


def _req(prompt=1024, bound=500, rid="rid-1"):
    req = types.SimpleNamespace(
        rid=rid,
        fill_ids=list(range(prompt)),
        sampling_params=types.SimpleNamespace(max_new_tokens=bound),
    )
    setattr(req, AME_CONTEXT_ATTR, _context())
    setattr(req, AME_CONTEXT_DIGEST_ATTR, ame_context_digest(_context()))
    return req


def test_shadow_plan_is_strict_and_binds_whole_vector_digests():
    plan = LLMShadowPlan.from_mapping(_plan_mapping())
    assert plan.component_instance_id == "llm:qwen3-4b:kv"
    assert len(plan.candidates) == 2
    assert len(plan.plan_digest) == 64

    extra = _plan_mapping()
    extra["candidate_budget_bytes"] = 1
    with pytest.raises(AMEShadowProjectionError, match="exactly"):
        LLMShadowPlan.from_mapping(extra)

    duplicate = _plan_mapping()
    duplicate["candidates"][1]["candidate_vector_digest"] = "a" * 64
    with pytest.raises(AMEShadowProjectionError, match="duplicate"):
        LLMShadowPlan.from_mapping(duplicate)


def test_projector_proves_only_hard_floor_or_isolated_bound():
    plan = LLMShadowPlan.from_mapping(_plan_mapping())
    adder = _adder()
    state = LLMObservedStateTracker().observe(adder, plan.component_instance_id)
    demand = materialize_llm_demand(_req())

    low = project_candidate_feasibility(
        demand=demand,
        candidate=plan.candidates[0],
        plan=plan,
        state_stamp=state,
    )
    high = project_candidate_feasibility(
        demand=demand,
        candidate=plan.candidates[1],
        plan=plan,
        state_stamp=state,
    )
    assert (low["feasibility"], low["proof_class"]) == (
        "INFEASIBLE",
        "HARD_INPUT_FLOOR",
    )
    assert (high["feasibility"], high["proof_class"]) == (
        "FEASIBLE",
        "BOUND_GUARANTEE",
    )
    assert low["actuation"] is None and low["side_effects"] is False


def test_concurrency_is_unknown_but_cannot_hide_a_hard_floor():
    plan = LLMShadowPlan.from_mapping(_plan_mapping())
    adder = _adder()
    adder.running_batch.reqs.append(types.SimpleNamespace(rid="foreign"))
    state = LLMObservedStateTracker().observe(adder, plan.component_instance_id)

    normal = project_candidate_feasibility(
        demand=materialize_llm_demand(_req(prompt=100, bound=100)),
        candidate=plan.candidates[1],
        plan=plan,
        state_stamp=state,
    )
    hard = project_candidate_feasibility(
        demand=materialize_llm_demand(_req(prompt=3000, bound=1)),
        candidate=plan.candidates[1],
        plan=plan,
        state_stamp=state,
    )
    assert normal["feasibility"] == "UNKNOWN"
    assert normal["reason"] == "CONCURRENT_INTERFERENCE_ENVELOPE_UNAVAILABLE"
    assert hard["proof_class"] == "HARD_INPUT_FLOOR"


def test_observed_state_epochs_are_stable_and_explicitly_not_terminals():
    plan = LLMShadowPlan.from_mapping(_plan_mapping())
    adder = _adder()
    tracker = LLMObservedStateTracker()
    first = tracker.observe(adder, plan.component_instance_id)
    same = tracker.observe(adder, plan.component_instance_id)
    assert first["state_stamp_digest"] == same["state_stamp_digest"]
    assert first["strong_budget_terminal"] is False
    assert first["budget_generation_source"] == (
        "OBSERVED_LOCAL_NOT_COMMAND_TERMINAL"
    )

    adder.can_run_list.append(types.SimpleNamespace(rid="new"))
    changed = tracker.observe(adder, plan.component_instance_id)
    assert changed["reservation_generation"] == first["reservation_generation"] + 1
    assert changed["state_sequence"] == first["state_sequence"] + 1
    assert changed["state_stamp_digest"] != first["state_stamp_digest"]


def test_prefill_patch_observes_upstream_without_changing_result(tmp_path, monkeypatch):
    plan_path = tmp_path / "shadow-plan.json"
    plan_path.write_text(json.dumps(_plan_mapping()), encoding="utf-8")
    monkeypatch.setenv("KVCACHED_AME_SHADOW_PLAN", str(plan_path))
    monkeypatch.setenv("KVCACHED_AME_SHADOW_PLAN_REQUIRED", "true")

    module = types.ModuleType("fake_schedule_policy")

    class PrefillAdder:
        def __init__(self):
            state = _adder()
            self.tree_cache = state.tree_cache
            self.token_to_kv_pool_allocator = state.token_to_kv_pool_allocator
            self.running_batch = state.running_batch
            self.can_run_list = state.can_run_list

        def add_one_req(
            self, req, has_chunked_req, truncation_align_size=None
        ):
            self.can_run_list.append(req)
            return "CONTINUE"

    module.PrefillAdder = PrefillAdder
    assert AMEShadowPrefillPatch().patch_prefill(module)
    adder = PrefillAdder()
    emitted = []
    setattr(adder.tree_cache, AME_SHADOW_SINK_ATTR, emitted.append)
    req = _req()
    result = adder.add_one_req(req, False, None)

    records = getattr(req, AME_SHADOW_RECORD_ATTR)
    assert result == "CONTINUE"
    assert len(records) == len(emitted) == 2
    assert [item["proof_class"] for item in records] == [
        "HARD_INPUT_FLOOR",
        "BOUND_GUARANTEE",
    ]
    assert all(item["upstream_admitted"] is True for item in records)
    assert all(item["upstream_state_changed"] is True for item in records)
    assert adder.token_to_kv_pool_allocator.kvcached_allocator.resize_calls == 0


def test_prefill_patch_can_require_an_os_owned_plan(monkeypatch):
    monkeypatch.delenv("KVCACHED_AME_SHADOW_PLAN", raising=False)
    monkeypatch.setenv("KVCACHED_AME_SHADOW_PLAN_REQUIRED", "true")
    module = types.ModuleType("missing_plan_schedule_policy")

    class PrefillAdder:
        def add_one_req(
            self, req, has_chunked_req, truncation_align_size=None
        ):
            raise AssertionError("upstream must not run without required plan")

    module.PrefillAdder = PrefillAdder
    assert AMEShadowPrefillPatch().patch_prefill(module)
    with pytest.raises(AMEShadowProjectionError, match="without a frozen"):
        PrefillAdder().add_one_req(_req(), False, None)
