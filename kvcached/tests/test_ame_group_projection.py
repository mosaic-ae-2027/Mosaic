import json
import types

import pytest

from kvcached.integration.sglang.ame_context import (
    AME_CONTEXT_ATTR,
    AME_CONTEXT_DIGEST_ATTR,
    ame_context_digest,
)
from kvcached.integration.sglang.ame_group_projection import (
    AME_GROUP_RECORD_ATTR,
    AME_GROUP_SINK_ATTR,
    AMEGroupProjectionError,
    LLMSiblingGroupPlan,
    observe_sibling_group,
)
from kvcached.integration.sglang.ame_shadow_patches import AMEShadowPrefillPatch
from kvcached.integration.sglang.ame_shadow_projection import (
    LLMObservedStateTracker,
    LLMShadowPlan,
    materialize_llm_demand,
)


MIB = 1024 * 1024
PAGE_GROUP_BYTES = 144 * MIB


def _context(child: int):
    return {
        "schema_version": "ame.request-context.v1",
        "problem_id": "opencode:instance-1",
        "root_id": "root-1",
        "continuation_id": f"child-{child}",
        "semantic_epoch": 7,
        "parent_continuation_id": "parent",
        "join_path": ["children", f"branch-{child}"],
        "root_weight": 1.0,
        "trace_id": "trace-1",
    }


def _shadow_mapping():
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
                "candidate_budget_bytes": 3 * PAGE_GROUP_BYTES,
            },
        ],
    }


def _group_mapping(shadow_plan):
    return {
        "schema_version": "ame.llm-sibling-group-plan.v1",
        "component_instance_id": shadow_plan.component_instance_id,
        "catalog_binding_digest": shadow_plan.catalog_binding_digest,
        "shadow_plan_digest": shadow_plan.plan_digest,
        "groups": [
            {
                "group_id": "wait:children",
                "problem_id": "opencode:instance-1",
                "root_id": "root-1",
                "semantic_epoch": 7,
                "join_operator": "ALL",
                "members": [
                    {
                        "factor_id": "factor:investigator",
                        "continuation_id": "child-1",
                        "join_path": ["children", "branch-1"],
                        "factor_join_path_digest": "3" * 64,
                        "effect_source_digest": "1" * 64,
                    },
                    {
                        "factor_id": "factor:patch-planner",
                        "continuation_id": "child-2",
                        "join_path": ["children", "branch-2"],
                        "factor_join_path_digest": "4" * 64,
                        "effect_source_digest": "2" * 64,
                    },
                ],
            }
        ],
    }


class FakePageAllocator:
    page_size = 2 * MIB


class FakeKVCachedAllocator:
    block_mem_size = 2048
    num_layers = 36
    num_kv_buffers = 2
    mem_size = 3 * FakePageAllocator.page_size
    target_num_blocks = None
    in_shrink = False
    full_pages = {}
    avail_pages = {}
    null_block = [0]

    def __init__(self):
        self.page_allocator = FakePageAllocator()

    def get_mapped_memory_size(self):
        return 0

    def _get_num_alloced_blocks(self):
        return 1

    def available_size(self):
        return 3071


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


def _req(child: int, *, prompt=700, bound=500, rid=None):
    context = _context(child)
    req = types.SimpleNamespace(
        rid=rid or f"rid-{child}",
        fill_ids=list(range(prompt)),
        sampling_params=types.SimpleNamespace(max_new_tokens=bound),
    )
    setattr(req, AME_CONTEXT_ATTR, context)
    setattr(req, AME_CONTEXT_DIGEST_ATTR, ame_context_digest(context))
    return req


def _plans():
    shadow = LLMShadowPlan.from_mapping(_shadow_mapping())
    group = LLMSiblingGroupPlan.from_mapping(_group_mapping(shadow))
    return shadow, group


def _strong_state(adder, component_id):
    state = dict(LLMObservedStateTracker().observe(adder, component_id))
    state["strong_budget_terminal"] = True
    state["budget_terminal_digest"] = "d" * 64
    return state


def test_sibling_plan_is_strict_and_bound_to_shadow_plan():
    shadow, group = _plans()
    group.validate_shadow_plan(shadow)
    assert group.groups[0].join_operator == "ALL"
    assert [item.factor_id for item in group.groups[0].members] == [
        "factor:investigator",
        "factor:patch-planner",
    ]

    wrong = _group_mapping(shadow)
    wrong["shadow_plan_digest"] = "f" * 64
    with pytest.raises(AMEGroupProjectionError, match="not bound"):
        LLMSiblingGroupPlan.from_mapping(wrong).validate_shadow_plan(shadow)

    duplicate = _group_mapping(shadow)
    duplicate["groups"][0]["members"][1]["continuation_id"] = "child-1"
    duplicate["groups"][0]["members"][1]["join_path"] = [
        "children",
        "branch-1",
    ]
    with pytest.raises(AMEGroupProjectionError, match="duplicate"):
        LLMSiblingGroupPlan.from_mapping(duplicate)


def test_declared_live_siblings_form_one_joint_demand_and_catalog_key():
    shadow, group = _plans()
    adder = _adder()
    first = _req(1)
    first_records = observe_sibling_group(
        adder=adder,
        req=first,
        demand=materialize_llm_demand(first),
        shadow_plan=shadow,
        group_plan=group,
        state_stamp=_strong_state(adder, shadow.component_instance_id),
    )
    assert all(not item["group_complete"] for item in first_records)
    assert all(
        item["reason"] == "DECLARED_SIBLING_GROUP_INCOMPLETE"
        for item in first_records
    )

    adder.can_run_list.append(first)
    second = _req(2)
    complete = observe_sibling_group(
        adder=adder,
        req=second,
        demand=materialize_llm_demand(second),
        shadow_plan=shadow,
        group_plan=group,
        state_stamp=_strong_state(adder, shadow.component_instance_id),
    )
    assert all(item["group_complete"] for item in complete)
    assert all(item["controlled_sibling_group"] for item in complete)
    assert all(not item["foreign_rids"] for item in complete)
    assert all(
        item["catalog_lookup_status"] == "READY_FOR_CATALOG_LOOKUP"
        for item in complete
    )
    assert (complete[0]["feasibility"], complete[0]["proof_class"]) == (
        "INFEASIBLE",
        "HARD_GROUP_INPUT_FLOOR",
    )
    assert (complete[1]["feasibility"], complete[1]["proof_class"]) == (
        "FEASIBLE",
        "JOINT_BOUND_GUARANTEE",
    )
    assert complete[1]["minimum_required_token_blocks"] == 1401
    assert complete[1]["projected_required_token_blocks"] == 2401
    assert len(complete[1]["catalog_lookup_key_digest"]) == 64

    refinement = _req(2, rid="later-rid")
    assert not observe_sibling_group(
        adder=adder,
        req=refinement,
        demand=materialize_llm_demand(refinement),
        shadow_plan=shadow,
        group_plan=group,
        state_stamp=_strong_state(adder, shadow.component_instance_id),
    )


def test_undeclared_concurrency_and_nonoverlap_stay_unknown():
    shadow, group = _plans()
    adder = _adder()
    first = _req(1)
    observe_sibling_group(
        adder=adder,
        req=first,
        demand=materialize_llm_demand(first),
        shadow_plan=shadow,
        group_plan=group,
        state_stamp=_strong_state(adder, shadow.component_instance_id),
    )
    adder.can_run_list.extend([first, types.SimpleNamespace(rid="foreign")])
    second = _req(2, prompt=100, bound=100)
    records = observe_sibling_group(
        adder=adder,
        req=second,
        demand=materialize_llm_demand(second),
        shadow_plan=shadow,
        group_plan=group,
        state_stamp=_strong_state(adder, shadow.component_instance_id),
    )
    assert records[1]["reason"] == "UNDECLARED_CONCURRENT_INTERFERENCE"
    assert records[1]["foreign_rids"] == ["foreign"]
    assert records[1]["catalog_lookup_status"] == (
        "NOT_READY_FOR_CATALOG_LOOKUP"
    )

    shadow2, group2 = _plans()
    adder2 = _adder()
    gone = _req(1, rid="gone")
    observe_sibling_group(
        adder=adder2,
        req=gone,
        demand=materialize_llm_demand(gone),
        shadow_plan=shadow2,
        group_plan=group2,
        state_stamp=_strong_state(adder2, shadow2.component_instance_id),
    )
    current = _req(2, rid="current")
    nonoverlap = observe_sibling_group(
        adder=adder2,
        req=current,
        demand=materialize_llm_demand(current),
        shadow_plan=shadow2,
        group_plan=group2,
        state_stamp=_strong_state(adder2, shadow2.component_instance_id),
    )
    assert nonoverlap[1]["reason"] == (
        "DECLARED_MEMBERS_NOT_SIMULTANEOUSLY_LIVE"
    )
    assert nonoverlap[1]["missing_live_rids"] == ["gone"]


def test_group_projection_rejects_demand_context_identity_drift():
    shadow, group = _plans()
    adder = _adder()
    req = _req(1)
    demand = dict(materialize_llm_demand(req))
    demand["semantic_epoch"] = 8
    with pytest.raises(AMEGroupProjectionError, match="semantic_epoch"):
        observe_sibling_group(
            adder=adder,
            req=req,
            demand=demand,
            shadow_plan=shadow,
            group_plan=group,
            state_stamp=_strong_state(adder, shadow.component_instance_id),
        )


def test_prefill_patch_emits_group_records_without_changing_admission(
    tmp_path, monkeypatch
):
    shadow, group = _plans()
    shadow_path = tmp_path / "shadow.json"
    group_path = tmp_path / "group.json"
    shadow_value = _shadow_mapping()
    group_value = _group_mapping(shadow)
    shadow_path.write_text(json.dumps(shadow_value), encoding="utf-8")
    group_path.write_text(json.dumps(group_value), encoding="utf-8")
    monkeypatch.setenv("KVCACHED_AME_SHADOW_PLAN", str(shadow_path))
    monkeypatch.setenv("KVCACHED_AME_GROUP_PLAN", str(group_path))
    monkeypatch.setenv("KVCACHED_AME_GROUP_PLAN_REQUIRED", "true")

    module = types.ModuleType("fake_group_schedule_policy")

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
    setattr(adder.tree_cache, AME_GROUP_SINK_ATTR, emitted.append)

    first = _req(1)
    second = _req(2)
    assert adder.add_one_req(first, False, None) == "CONTINUE"
    assert adder.add_one_req(second, False, None) == "CONTINUE"
    records = getattr(second, AME_GROUP_RECORD_ATTR)
    assert len(emitted) == 4
    assert len(records) == 2
    assert all(item["group_complete"] for item in records)
    assert all(item["upstream_admitted"] for item in records)
    assert adder.can_run_list == [first, second]
