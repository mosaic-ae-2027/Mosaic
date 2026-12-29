from __future__ import annotations

import hashlib

from kvcached.cmm_adapter.retention import (
    estimate_latent_semantic_recovery_debt,
    lower_live_cmm_semantic_retention_plan,
)
from ams import (
    SemanticResidencyIntent,
    make_opaque_scope_digest,
)


COMPONENT = "parent"
PHYSICAL = hashlib.sha256(b"physical").hexdigest()
MIB = 1024 * 1024


class Prior:
    def predict(self, tokens):
        return tokens / 10000.0, 0.0


def _state(sessions, *, running_requests=None):
    return {
        "component_instance_id": COMPONENT,
        "physical_state_digest": PHYSICAL,
        "geometry": {
            "tokens_per_page_group": 1024,
            "page_group_bytes": 144 * MIB,
        },
        "sessions": sessions,
        "running_requests": list(running_requests or ()),
        "pending_requests": [],
    }


def _intent(scope):
    return SemanticResidencyIntent(
        component_instance_id=COMPONENT,
        opaque_scope_digest=make_opaque_scope_digest(COMPONENT, scope),
        lifecycle="SUSPENDED",
        return_class="MUST",
        frontier_relation="BLOCKS_FRONTIER",
        root_weight=1.0,
        semantic_epoch=7,
        confidence=1.0,
    )


def _may_intent(scope):
    return SemanticResidencyIntent(
        component_instance_id=COMPONENT,
        opaque_scope_digest=make_opaque_scope_digest(COMPONENT, scope),
        lifecycle="SUSPENDED",
        return_class="MAY",
        frontier_relation="OFF_FRONTIER",
        root_weight=1.0,
        semantic_epoch=7,
        confidence=1.0,
        attained_progress_ordinal=4,
    )


def test_lowering_reserves_one_declared_return_and_selects_exact_residency():
    sessions = [
        {"resource_scope_id": "a", "exclusive_resident_tokens": 8192},
        {"resource_scope_id": "b", "exclusive_resident_tokens": 16384},
    ]
    # 64 groups total.  Reserve ceil((32K live context + 16K output)/1K)=48,
    # leaving 16 groups for exact residency.
    target = 64 * 144 * MIB
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=target,
        state=_state(
            sessions,
            running_requests=[
                {
                    "input_tokens": 32768,
                    "requested_generation_bound_tokens": 16384,
                }
            ],
        ),
        bindings=[{"last_completed_context_tokens": 32768}],
        intents=(_intent("a"), _intent("b")),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=7,
    )

    assert plan.service_reserve_bytes == 48 * 144 * MIB
    assert plan.retention_capacity_bytes == 16 * 144 * MIB
    assert set(plan.selected_scope_digests) == {
        make_opaque_scope_digest(COMPONENT, "b")
    }


def test_suspended_context_is_not_double_charged_as_service_reserve():
    sessions = [
        {"resource_scope_id": "a", "exclusive_resident_tokens": 32768}
    ]
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=64 * 144 * MIB,
        state=_state(sessions),
        bindings=[{"last_completed_context_tokens": 32768}],
        intents=(_intent("a"),),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=7,
    )

    assert plan.service_reserve_bytes == 0
    assert plan.selected_scope_digests == (
        make_opaque_scope_digest(COMPONENT, "a"),
    )


def test_retention_atom_is_charged_for_its_complete_terminal_path():
    sessions = [
        {
            "resource_scope_id": "a",
            "exclusive_resident_tokens": 1024,
            "shared_resident_tokens": 3072,
            "resident_path_tokens": 4096,
        },
        {
            "resource_scope_id": "b",
            "exclusive_resident_tokens": 1024,
            "shared_resident_tokens": 3072,
            "resident_path_tokens": 4096,
        },
    ]
    # Each semantic protection operation locks a complete four-group terminal
    # path.  A six-group retention envelope can therefore admit exactly one
    # scope.  Charging only the one exclusive group would incorrectly admit
    # both and consume memory reserved for request service.
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=6 * 144 * MIB,
        state=_state(sessions),
        bindings=[],
        intents=(_intent("a"), _intent("b")),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=0,
        semantic_epoch=7,
    )

    assert len(plan.selected_scope_digests) == 1
    assert plan.selected_resident_bytes == 4 * 144 * MIB
    assert plan.retention_capacity_bytes == 6 * 144 * MIB


def test_shared_only_terminal_path_has_zero_unique_recovery_value():
    sessions = [
        {
            "resource_scope_id": "a",
            "exclusive_resident_tokens": 0,
            "shared_resident_tokens": 4096,
            "resident_path_tokens": 4096,
        }
    ]
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=8 * 144 * MIB,
        state=_state(sessions),
        bindings=[],
        intents=(_intent("a"),),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=0,
        semantic_epoch=7,
    )

    assert plan.admitted_exact_recovery_seconds == 0.0
    assert plan.selected_avoided_recovery_seconds == 0.0


def test_opportunistic_may_retention_uses_only_residual_capacity():
    sessions = [
        {"resource_scope_id": "must", "exclusive_resident_tokens": 8192},
        {"resource_scope_id": "may", "exclusive_resident_tokens": 8192},
    ]
    target = 32 * 144 * MIB
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=target,
        state=_state(sessions),
        bindings=[],
        intents=(_intent("must"), _may_intent("may")),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=7,
        include_opportunistic=True,
    )

    assert set(plan.selected_scope_digests) == {
        make_opaque_scope_digest(COMPONENT, "must"),
        make_opaque_scope_digest(COMPONENT, "may"),
    }
    # MAY retention is deliberately not counted as recoverable value.
    assert plan.admitted_exact_recovery_seconds > 0.0
    assert plan.selected_avoided_recovery_seconds == plan.admitted_exact_recovery_seconds


def test_native_lock_and_shared_closure_are_reserved_once_as_aggregates():
    state = _state(
        [{"resource_scope_id": "a", "exclusive_resident_tokens": 8192}]
    )
    state["memory"] = {
        "mandatory_service_locked_token_blocks": 2048,
        "cross_session_shared_unique_resident_tokens": 1024,
    }
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=64 * 144 * MIB,
        state=state,
        bindings=[],
        intents=(_intent("a"),),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=7,
    )

    assert plan.service_reserve_bytes == 3 * 144 * MIB


def test_service_reserve_precedes_retention_with_one_admission_quantum():
    state = _state(
        [{"resource_scope_id": "a", "exclusive_resident_tokens": 8192}]
    )
    state["memory"] = {
        "mandatory_service_locked_token_blocks": 2048,
        "cross_session_shared_unique_resident_tokens": 0,
    }
    state["pending_requests"] = [
        {"admission_demand_tokens": 4096},
        {"admission_demand_tokens": 8192},
    ]
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=16 * 144 * MIB,
        state=state,
        bindings=[],
        intents=(_intent("a"),),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=7,
    )

    assert plan.service_reserve_bytes == 10 * 144 * MIB
    assert plan.retention_capacity_bytes == 6 * 144 * MIB
    assert plan.selected_scope_digests == ()


def test_lowering_emits_release_all_when_no_exact_state_is_resident():
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=64 * 144 * MIB,
        state=_state([]),
        bindings=[],
        intents=(),
        recovery_priors={},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=8,
    )

    assert plan.selected_scope_digests == ()
    assert plan.selected_resident_bytes == 0


def test_lowering_accepts_live_protocol_stamp_with_nested_physical_state():
    physical = _state(
        [{"resource_scope_id": "a", "exclusive_resident_tokens": 8192}]
    )
    stamp = {
        "component_instance_id": COMPONENT,
        "physical_state_digest": PHYSICAL,
        "physical_state": physical,
    }
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=64 * 144 * MIB,
        state=stamp,
        bindings=[{"last_completed_context_tokens": 32768}],
        intents=(_intent("a"),),
        recovery_priors={(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()},
        submitted_generation_bound_tokens=16384,
        semantic_epoch=7,
    )

    assert plan.physical_state_digest == PHYSICAL
    assert plan.selected_scope_digests == (
        make_opaque_scope_digest(COMPONENT, "a"),
    )


def test_private_actuation_can_retain_must_scope_before_profile_is_warm():
    plan = lower_live_cmm_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=64 * 144 * MIB,
        state=_state(
            [{"resource_scope_id": "a", "exclusive_resident_tokens": 8192}]
        ),
        bindings=[
            {
                "backend_session_id": "a",
                "last_completed_context_tokens": 8192,
            }
        ],
        intents=(_intent("a"),),
        recovery_priors={},
        submitted_generation_bound_tokens=0,
        semantic_epoch=7,
        require_recovery_prior=False,
    )

    assert plan.selected_scope_digests == (
        make_opaque_scope_digest(COMPONENT, "a"),
    )
    assert plan.selected_avoided_recovery_seconds == 0.0


def test_latent_exact_scope_contributes_debt_before_it_is_resident():
    """A GMM quote must price a MUST scope before CMM can lock its pages."""

    prior = {(COMPONENT, "DISCARD_ONLY", "TOKENS"): Prior()}
    binding = {
        "backend_session_id": "a",
        "last_completed_context_tokens": 32768,
    }
    constrained = estimate_latent_semantic_recovery_debt(
        component_instance_id=COMPONENT,
        target_budget_bytes=16 * 144 * MIB,
        state=_state([]),
        bindings=[binding],
        intents=(_intent("a"),),
        recovery_priors=prior,
        submitted_generation_bound_tokens=0,
    )
    sufficient = estimate_latent_semantic_recovery_debt(
        component_instance_id=COMPONENT,
        target_budget_bytes=64 * 144 * MIB,
        state=_state([]),
        bindings=[binding],
        intents=(_intent("a"),),
        recovery_priors=prior,
        submitted_generation_bound_tokens=0,
    )

    assert constrained > 0.0
    assert sufficient == 0.0
