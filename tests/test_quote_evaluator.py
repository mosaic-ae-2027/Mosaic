import hashlib

from gmm.online.contracts import (
    FEASIBLE,
)
from ams import SemanticResidencyIntent
from cmm.quote import (
    SCOPED,
    PrivateInterval,
    PrivateRecoveryEffect,
    PrivateTargetBudgetPreview,
)
from orchestration.quote_evaluator import (
    PrivateGlobalBudgetPreview,
    evaluate_budget_quotes,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _preview(
    component: str,
    source: int,
    target: int,
    service_seconds: float,
    *,
    effect: PrivateRecoveryEffect | None = None,
) -> PrivateTargetBudgetPreview:
    return PrivateTargetBudgetPreview(
        component_instance_id=component,
        source_budget_bytes=source,
        target_budget_bytes=target,
        service_work=PrivateInterval(service_seconds, service_seconds),
        service_rate=PrivateInterval(1.0, 1.0),
        service_horizon_seconds=20.0,
        recovery_effects=() if effect is None else (effect,),
        transition_seconds=PrivateInterval(0.0, 0.0),
        feasibility=FEASIBLE,
        exact_effect_set=True,
        confidence=1.0,
        semantic_epoch=5,
        physical_epoch=f"physical:{component}",
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
    )


def _domain():
    effect = PrivateRecoveryEffect(
        effect_digest=_digest("parent-live-effect"),
        ownership=SCOPED,
        recovery_seconds=PrivateInterval(10.0, 10.0),
        anonymous_owner_weight=PrivateInterval(0.01, 0.01),
        opaque_scope_digests=(_digest("parent-scope"),),
    )
    return (
        PrivateGlobalBudgetPreview(
            candidate_id="preserve",
            pool_budget_bytes=100,
            reserve_bytes=0,
            component_previews=(
                _preview("parent", 60, 60, 0.0),
                _preview("child", 40, 40, 5.0),
            ),
        ),
        PrivateGlobalBudgetPreview(
            candidate_id="evict",
            pool_budget_bytes=100,
            reserve_bytes=0,
            component_previews=(
                _preview("parent", 60, 40, 0.0, effect=effect),
                _preview("child", 40, 60, 0.0),
            ),
        ),
    )


def _intent(lifecycle="SUSPENDED"):
    return SemanticResidencyIntent(
        component_instance_id="parent",
        opaque_scope_digest=_digest("parent-scope"),
        lifecycle=lifecycle,
        return_class="MUST",
        frontier_relation="BLOCKS_FRONTIER",
        root_weight=1.0,
        semantic_epoch=5,
        confidence=1.0,
    )


def _walk_keys(value):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield str(key)
            yield from _walk_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_keys(nested)


def test_shadow_isolates_pl_recovery_mechanism() -> None:
    decision = evaluate_budget_quotes(
        _domain(),
        (_intent(),),
        current_candidate_id="preserve",
    )

    assert decision.ablation_invariant_verified is True
    assert decision.ours_os.selected_candidate_id == "evict"
    assert decision.ours_full.selected_candidate_id == "preserve"
    assert decision.selection_disagreement is True
    mapping = decision.to_mapping()
    assert mapping["allowed_arm_difference"] == "RECOVERY_DEBT_ONLY"
    assert mapping["actuation"] is None


def test_completed_semantics_removes_full_preservation_preference() -> None:
    decision = evaluate_budget_quotes(
        _domain(),
        (_intent(lifecycle="COMPLETED"),),
        current_candidate_id="preserve",
    )

    assert decision.ours_os.selected_candidate_id == "evict"
    assert decision.ours_full.selected_candidate_id == "evict"
    assert decision.selection_disagreement is False


def test_missing_semantics_falls_back_to_same_os_selection() -> None:
    decision = evaluate_budget_quotes(
        _domain(), (), current_candidate_id="preserve"
    )

    assert decision.ours_os.selected_candidate_id == "evict"
    assert decision.ours_full.selected_candidate_id == "evict"


def test_public_shadow_record_contains_no_native_state() -> None:
    mapping = evaluate_budget_quotes(
        _domain(),
        (_intent(),),
        current_candidate_id="preserve",
    ).to_mapping()
    keys = [item.lower() for item in _walk_keys(mapping)]

    assert not any("scope" in item for item in keys)
    assert not any("token" in item for item in keys)
    assert not any("radix" in item for item in keys)
