import hashlib
from dataclasses import replace

import pytest

from gmm.online.contracts import (
    FEASIBLE,
    GlobalBudgetCandidate,
    rank_global_budget_candidates,
)
from ams import SemanticResidencyIntent
from cmm.quote import (
    OURS_FULL,
    OURS_OS,
    SCOPED,
    ComponentLocalQuoteError,
    PrivateInterval,
    PrivateRecoveryEffect,
    PrivateTargetBudgetPreview,
    lower_component_budget_quote,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _intent(
    scope: str,
    *,
    component: str = "component-a",
    lifecycle: str = "SUSPENDED",
    return_class: str = "MUST",
    frontier: str = "BLOCKS_FRONTIER",
    weight: float = 1.0,
    confidence: float = 1.0,
) -> SemanticResidencyIntent:
    return SemanticResidencyIntent(
        component_instance_id=component,
        opaque_scope_digest=_digest(scope),
        lifecycle=lifecycle,
        return_class=return_class,
        frontier_relation=frontier,
        root_weight=weight,
        semantic_epoch=7,
        confidence=confidence,
    )


def _effect(scope: str = "scope-a") -> PrivateRecoveryEffect:
    return PrivateRecoveryEffect(
        effect_digest=_digest(f"effect:{scope}"),
        ownership=SCOPED,
        recovery_seconds=PrivateInterval(1.0, 2.0),
        anonymous_owner_weight=PrivateInterval(0.25, 0.5),
        opaque_scope_digests=(_digest(scope),),
    )


def _preview(
    *,
    component: str = "component-a",
    source: int = 60,
    target: int = 40,
    work: PrivateInterval = PrivateInterval(8.0, 12.0),
    rate: PrivateInterval = PrivateInterval(2.0, 4.0),
    effects: tuple[PrivateRecoveryEffect, ...] | None = None,
    transition: PrivateInterval = PrivateInterval(0.1, 0.2),
) -> PrivateTargetBudgetPreview:
    return PrivateTargetBudgetPreview(
        component_instance_id=component,
        source_budget_bytes=source,
        target_budget_bytes=target,
        service_work=work,
        service_rate=rate,
        service_horizon_seconds=5.0,
        recovery_effects=(_effect(),) if effects is None else effects,
        transition_seconds=transition,
        feasibility=FEASIBLE,
        exact_effect_set=True,
        confidence=0.9,
        semantic_epoch=7,
        physical_epoch="physical-3",
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
    )


def _walk_keys(value):
    if isinstance(value, dict):
        for key, nested in value.items():
            yield str(key)
            yield from _walk_keys(nested)
    elif isinstance(value, list):
        for nested in value:
            yield from _walk_keys(nested)


def test_service_debt_uses_work_conservation_and_horizon() -> None:
    quote = lower_component_budget_quote(
        _preview(), (), arm=OURS_OS
    ).quote

    assert quote.service_debt.lower == 2.0
    assert quote.service_debt.upper == 5.0
    assert quote.transition_cost.lower == 0.1
    assert quote.transition_cost.upper == 0.2


def test_full_changes_only_recovery_exposure() -> None:
    preview = _preview()
    os_quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote
    full_quote = lower_component_budget_quote(
        preview, (_intent("scope-a"),), arm=OURS_FULL
    ).quote

    assert full_quote.service_debt == os_quote.service_debt
    assert full_quote.transition_cost == os_quote.transition_cost
    assert (os_quote.recovery_debt.lower, os_quote.recovery_debt.upper) == (
        0.25,
        1.0,
    )
    assert (full_quote.recovery_debt.lower, full_quote.recovery_debt.upper) == (
        1.0,
        2.0,
    )


def test_candidate_semantic_debt_is_full_only() -> None:
    preview = _preview()
    preview = replace(
        preview,
        semantic_recovery_debt=PrivateInterval(0.0, 4.0),
    )
    os_quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote
    full_quote = lower_component_budget_quote(preview, (), arm=OURS_FULL).quote

    assert (os_quote.recovery_debt.lower, os_quote.recovery_debt.upper) == (
        0.25,
        1.0,
    )
    assert (full_quote.recovery_debt.lower, full_quote.recovery_debt.upper) == (
        0.25,
        5.0,
    )


def test_completed_state_has_zero_full_recovery_debt() -> None:
    full_quote = lower_component_budget_quote(
        _preview(),
        (_intent("scope-a", lifecycle="COMPLETED"),),
        arm=OURS_FULL,
    ).quote

    assert full_quote.recovery_debt.lower == 0.0
    assert full_quote.recovery_debt.upper == 0.0


def test_missing_semantics_falls_back_to_anonymous_os_bound() -> None:
    preview = _preview()
    os_quote = lower_component_budget_quote(preview, (), arm=OURS_OS).quote
    full_quote = lower_component_budget_quote(preview, (), arm=OURS_FULL).quote

    assert full_quote.recovery_debt == os_quote.recovery_debt


def test_uncertain_never_and_off_frontier_remain_intervals() -> None:
    never = lower_component_budget_quote(
        _preview(),
        (_intent("scope-a", return_class="NEVER", confidence=0.8),),
        arm=OURS_FULL,
    ).quote
    off_frontier = lower_component_budget_quote(
        _preview(),
        (_intent("scope-a", frontier="OFF_FRONTIER"),),
        arm=OURS_FULL,
    ).quote

    assert never.recovery_debt.lower == 0.0
    assert never.recovery_debt.upper == pytest.approx(0.4)
    assert off_frontier.recovery_debt.lower == 0.0
    assert off_frontier.recovery_debt.upper == 2.0


def test_public_quote_contains_no_private_effect_or_scope_fields() -> None:
    public = lower_component_budget_quote(
        _preview(), (_intent("scope-a"),), arm=OURS_FULL
    ).quote.to_mapping()
    keys = [key.lower() for key in _walk_keys(public)]

    assert not any("scope" in key for key in keys)
    allowed_effect_keys = {"private_effect_set_digest", "side_effects"}
    assert not any(
        "effect" in key for key in keys if key not in allowed_effect_keys
    )
    assert not any("token" in key for key in keys)


def test_future_observation_is_rejected() -> None:
    with pytest.raises(ComponentLocalQuoteError, match="after its cut"):
        replace(
            _preview(), latest_observation_finished_monotonic_ns=1_001
        )


def test_shared_execution_stall_fraction_is_bounded() -> None:
    with pytest.raises(ComponentLocalQuoteError, match="must lie in"):
        replace(
            _preview(),
            shared_execution_stall_fraction=PrivateInterval(0.0, 1.01),
        )


def test_private_effect_revalidation_fails_closed() -> None:
    preview = _preview()
    certificate = lower_component_budget_quote(preview, (), arm=OURS_OS)
    changed = replace(
        preview,
        recovery_effects=(
            replace(
                _effect(),
                recovery_seconds=PrivateInterval(2.0, 3.0),
            ),
        ),
    )

    assert (
        certificate.authorize_refreshed_preview(preview)
        == "CERTIFIED_EQUIVALENT_EFFECT_SET"
    )
    assert (
        certificate.authorize_refreshed_preview(changed)
        == "PRIVATE_EFFECT_SET_CHANGED"
    )


def _point_preview(
    component: str,
    source: int,
    target: int,
    service_seconds: float,
    effects: tuple[PrivateRecoveryEffect, ...] = (),
) -> PrivateTargetBudgetPreview:
    return _preview(
        component=component,
        source=source,
        target=target,
        work=PrivateInterval(service_seconds, service_seconds),
        rate=PrivateInterval(1.0, 1.0),
        effects=effects,
        transition=PrivateInterval(0.0, 0.0),
    )


def test_pl_recovery_debt_can_change_generic_budget_selection() -> None:
    live_effect = PrivateRecoveryEffect(
        effect_digest=_digest("live-effect"),
        ownership=SCOPED,
        recovery_seconds=PrivateInterval(10.0, 10.0),
        anonymous_owner_weight=PrivateInterval(0.01, 0.01),
        opaque_scope_digests=(_digest("live-parent"),),
    )
    preserve_a = _point_preview("component-a", 60, 60, 0.0)
    preserve_b = _point_preview("component-b", 40, 40, 5.0)
    evict_a = _point_preview(
        "component-a", 60, 40, 0.0, effects=(live_effect,)
    )
    evict_b = _point_preview("component-b", 40, 60, 0.0)
    intent = _intent("live-parent", component="component-a")

    os_candidates = (
        GlobalBudgetCandidate(
            candidate_id="preserve",
            pool_budget_bytes=100,
            reserve_bytes=0,
            quotes=(
                lower_component_budget_quote(
                    preserve_a, (), arm=OURS_OS
                ).quote,
                lower_component_budget_quote(
                    preserve_b, (), arm=OURS_OS
                ).quote,
            ),
        ),
        GlobalBudgetCandidate(
            candidate_id="evict",
            pool_budget_bytes=100,
            reserve_bytes=0,
            quotes=(
                lower_component_budget_quote(
                    evict_a, (), arm=OURS_OS
                ).quote,
                lower_component_budget_quote(
                    evict_b, (), arm=OURS_OS
                ).quote,
            ),
        ),
    )
    full_candidates = (
        GlobalBudgetCandidate(
            candidate_id="preserve",
            pool_budget_bytes=100,
            reserve_bytes=0,
            quotes=(
                lower_component_budget_quote(
                    preserve_a, (intent,), arm=OURS_FULL
                ).quote,
                lower_component_budget_quote(
                    preserve_b, (), arm=OURS_FULL
                ).quote,
            ),
        ),
        GlobalBudgetCandidate(
            candidate_id="evict",
            pool_budget_bytes=100,
            reserve_bytes=0,
            quotes=(
                lower_component_budget_quote(
                    evict_a, (intent,), arm=OURS_FULL
                ).quote,
                lower_component_budget_quote(
                    evict_b, (), arm=OURS_FULL
                ).quote,
            ),
        ),
    )

    os_choice = rank_global_budget_candidates(
        os_candidates,
        current_candidate_id="preserve",
        hysteresis_seconds=0.0,
    )
    full_choice = rank_global_budget_candidates(
        full_candidates,
        current_candidate_id="preserve",
        hysteresis_seconds=0.0,
    )

    assert os_choice.selected_candidate_id == "evict"
    assert full_choice.selected_candidate_id == "preserve"
