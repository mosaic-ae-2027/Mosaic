from __future__ import annotations

import hashlib

import pytest

from kvcached.integration.sglang.ame_semantic_retention import (
    normalize_private_retention_plan,
)
from cmm.retention import (
    PrivateRetentionAtom,
    SemanticRetentionPlanError,
    lower_exact_semantic_retention_plan,
    make_empty_semantic_retention_plan,
)


COMPONENT = "parent-engine"
PHYSICAL = hashlib.sha256(b"physical").hexdigest()


def _atom(
    name: str,
    *,
    size: int,
    recovery: float,
    return_class: str = "MUST",
    relation: str = "BLOCKS_FRONTIER",
    lifecycle: str = "SUSPENDED",
    ordinal: int = 0,
    pending: int = 0,
) -> PrivateRetentionAtom:
    return PrivateRetentionAtom(
        component_instance_id=COMPONENT,
        opaque_scope_digest=hashlib.sha256(name.encode()).hexdigest(),
        resident_bytes=size,
        recovery_seconds=recovery,
        root_weight=1.0,
        lifecycle=lifecycle,
        return_class=return_class,
        frontier_relation=relation,
        semantic_epoch=7,
        physical_state_digest=PHYSICAL,
        attained_progress_ordinal=ordinal,
        pending_request_count=pending,
    )


def test_exact_plan_selects_value_optimal_whole_objects() -> None:
    atoms = (
        _atom("large", size=7, recovery=8.0),
        _atom("small-a", size=4, recovery=5.0),
        _atom("small-b", size=4, recovery=5.0),
    )
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=13,
        service_reserve_bytes=5,
        atoms=atoms,
    )

    assert plan.retention_capacity_bytes == 8
    assert plan.selected_resident_bytes == 8
    assert plan.selected_avoided_recovery_seconds == 10.0
    assert plan.residual_recovery_seconds == 8.0
    assert set(plan.selected_scope_digests) == {
        atoms[1].opaque_scope_digest,
        atoms[2].opaque_scope_digest,
    }


def test_exact_plan_prioritizes_avoided_recovery_before_progress() -> None:
    early_expensive = _atom("early-expensive", size=5, recovery=100.0, ordinal=2)
    later = _atom("later", size=5, recovery=1.0, ordinal=9)
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=5,
        service_reserve_bytes=0,
        atoms=(early_expensive, later),
    )

    # A progressed continuation is not a future-call probability.  The CMM
    # should retain the scope whose eviction would cost more recovery work.
    assert plan.selected_scope_digests == (early_expensive.opaque_scope_digest,)


def test_uncalibrated_must_obligation_remains_locally_retainable() -> None:
    """Missing seconds calibration must not erase a lifecycle fact."""

    first = _atom("first", size=5, recovery=0.0, ordinal=1)
    progressed = _atom("progressed", size=5, recovery=0.0, ordinal=2)
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=5,
        service_reserve_bytes=0,
        atoms=(first, progressed),
    )

    assert plan.selected_scope_digests == (progressed.opaque_scope_digest,)
    assert plan.selected_avoided_recovery_seconds == 0.0
    assert plan.residual_recovery_seconds == 0.0


def test_exact_plan_uses_observed_pending_handoff_as_recovery_tiebreak() -> None:
    # Both scopes have the same footprint and equal recovery value.  The first
    # one has a request already waiting for this scope's continuation.  A
    # private CMM can observe this handoff relation; the GMM must not need to
    # understand it.
    pending = _atom("pending", size=5, recovery=1.0, pending=1)
    equal = _atom("equal", size=5, recovery=1.0, pending=0)
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=5,
        service_reserve_bytes=0,
        atoms=(pending, equal),
    )

    assert plan.selected_scope_digests == (pending.opaque_scope_digest,)


def test_equal_value_plan_preserves_feasible_incumbent_before_progress():
    incumbent = _atom("incumbent", size=5, recovery=1.0, ordinal=1)
    progressed = _atom("progressed", size=5, recovery=1.0, ordinal=9)
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=5,
        service_reserve_bytes=0,
        atoms=(incumbent, progressed),
        incumbent_scope_digests=(incumbent.opaque_scope_digest,),
    )

    assert plan.selected_scope_digests == (incumbent.opaque_scope_digest,)


def test_optional_plan_preserves_incumbent_without_inventing_recovery_value():
    incumbent = _atom(
        "may-incumbent",
        size=5,
        recovery=100.0,
        return_class="MAY",
        relation="OFF_FRONTIER",
        ordinal=1,
    )
    progressed = _atom(
        "may-progressed",
        size=5,
        recovery=100.0,
        return_class="MAY",
        relation="OFF_FRONTIER",
        ordinal=9,
    )
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=5,
        service_reserve_bytes=0,
        atoms=(incumbent, progressed),
        opportunistic_atoms=(incumbent, progressed),
        incumbent_scope_digests=(incumbent.opaque_scope_digest,),
    )

    assert plan.selected_scope_digests == (incumbent.opaque_scope_digest,)
    assert plan.selected_avoided_recovery_seconds == 0.0


def test_first_treatment_does_not_invent_value_for_may_or_off_frontier() -> None:
    exact = _atom("exact", size=5, recovery=3.0)
    may = _atom("may", size=1, recovery=100.0, return_class="MAY")
    off = _atom("off", size=1, recovery=100.0, relation="OFF_FRONTIER")
    live = _atom("live", size=1, recovery=100.0, lifecycle="LIVE")
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=6,
        service_reserve_bytes=0,
        atoms=(exact, may, off, live),
    )

    assert plan.selected_scope_digests == (exact.opaque_scope_digest,)
    assert plan.admitted_exact_recovery_seconds == 3.0
    assert plan.residual_recovery_seconds == 0.0


def test_no_exact_obligation_plan_has_cmm_stable_digest() -> None:
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=6,
        service_reserve_bytes=0,
        atoms=(_atom("may-only", size=1, recovery=3.0, return_class="MAY"),),
    )

    normalized = normalize_private_retention_plan(plan.to_private_mapping())
    assert normalized["plan_digest"] == plan.plan_digest
    assert normalized["admitted_exact_recovery_seconds"] == 0.0


def test_plan_is_deterministic_under_atom_order() -> None:
    atoms = (
        _atom("a", size=3, recovery=4.0),
        _atom("b", size=3, recovery=4.0),
        _atom("c", size=3, recovery=4.0),
    )
    left = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=6,
        service_reserve_bytes=0,
        atoms=atoms,
    )
    right = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=6,
        service_reserve_bytes=0,
        atoms=tuple(reversed(atoms)),
    )

    assert left.plan_digest == right.plan_digest
    assert left.selected_scope_digests == right.selected_scope_digests


def test_public_projection_exposes_no_scope_or_native_type() -> None:
    atom = _atom("private-session", size=5, recovery=3.0)
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=5,
        service_reserve_bytes=0,
        atoms=(atom,),
    )

    public = plan.public_cost_projection()
    encoded = str(public)
    assert atom.opaque_scope_digest not in encoded
    assert "session" not in encoded.lower()
    assert set(public) == {
        "target_budget_bytes",
        "recovery_debt_seconds",
        "semantic_epoch",
        "physical_state_digest",
        "private_plan_digest",
    }


def test_unequal_component_pages_conserve_bytes_not_page_count() -> None:
    mib = 1024 * 1024
    qwen4b_unit = 144 * mib
    qwen1p7b_unit = 112 * mib
    control = {"parent": 28 * qwen4b_unit, "child": 36 * qwen1p7b_unit}
    shifted = {"parent": 35 * qwen4b_unit, "child": 27 * qwen1p7b_unit}

    assert sum(control.values()) == sum(shifted.values()) == 8064 * mib
    assert 28 + 36 != 35 + 27


def test_fail_closed_on_mixed_epoch_or_insufficient_service_budget() -> None:
    first = _atom("first", size=5, recovery=3.0)
    second = PrivateRetentionAtom(
        **{
            **first.__dict__,
            "opaque_scope_digest": hashlib.sha256(b"two").hexdigest(),
            "semantic_epoch": 8,
        }
    )
    with pytest.raises(SemanticRetentionPlanError, match="one semantic"):
        lower_exact_semantic_retention_plan(
            component_instance_id=COMPONENT,
            target_budget_bytes=10,
            service_reserve_bytes=0,
            atoms=(first, second),
        )
    with pytest.raises(SemanticRetentionPlanError, match="cannot exceed"):
        lower_exact_semantic_retention_plan(
            component_instance_id=COMPONENT,
            target_budget_bytes=4,
            service_reserve_bytes=5,
            atoms=(first,),
        )


def test_empty_plan_explicitly_releases_all_without_fake_state() -> None:
    plan = make_empty_semantic_retention_plan(
        component_instance_id=COMPONENT,
        target_budget_bytes=10,
        service_reserve_bytes=4,
        semantic_epoch=9,
        physical_state_digest=PHYSICAL,
    )

    assert plan.retention_capacity_bytes == 6
    assert plan.selected_scope_digests == ()
    assert plan.admitted_exact_recovery_seconds == 0.0
    assert plan.residual_recovery_seconds == 0.0
