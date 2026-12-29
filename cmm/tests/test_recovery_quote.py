import hashlib
from dataclasses import replace

import pytest

from gmm.online.contracts import (
    FEASIBLE,
)
from ams import SemanticResidencyIntent
from cmm.quote import (
    OURS_FULL,
    OURS_OS,
    SCOPED,
    PrivateInterval,
    PrivateRecoveryEffect,
    PrivateTargetBudgetPreview,
)
from cmm.recovery_quote import (
    lower_component_recovery_risk_quote,
)


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def _preview(*, with_expected_cost: bool = True) -> PrivateTargetBudgetPreview:
    effect = PrivateRecoveryEffect(
        effect_digest=_digest("effect"),
        ownership=SCOPED,
        recovery_seconds=PrivateInterval(0.0, 2.0),
        anonymous_owner_weight=PrivateInterval(0.0, 1.0),
        opaque_scope_digests=(_digest("scope"),),
        expected_recovery_seconds=0.1 if with_expected_cost else None,
        recovery_uncertainty_seconds=0.02 if with_expected_cost else None,
        anonymous_owner_mean=0.2 if with_expected_cost else None,
    )
    return PrivateTargetBudgetPreview(
        component_instance_id="component-a",
        source_budget_bytes=60,
        target_budget_bytes=40,
        service_work=PrivateInterval(1.0, 1.0),
        service_rate=PrivateInterval(1.0, 1.0),
        service_horizon_seconds=2.0,
        recovery_effects=(effect,),
        transition_seconds=PrivateInterval(0.0, 0.0),
        feasibility=FEASIBLE,
        exact_effect_set=True,
        confidence=1.0,
        semantic_epoch=7,
        physical_epoch="physical-1",
        cut_monotonic_ns=1_000,
        latest_observation_finished_monotonic_ns=900,
    )


def _must_return_intent() -> SemanticResidencyIntent:
    return SemanticResidencyIntent(
        component_instance_id="component-a",
        opaque_scope_digest=_digest("scope"),
        lifecycle="SUSPENDED",
        return_class="MUST",
        frontier_relation="BLOCKS_FRONTIER",
        root_weight=1.0,
        semantic_epoch=7,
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


def test_full_exposes_semantic_recovery_value_in_common_seconds() -> None:
    preview = _preview()
    os_quote = lower_component_recovery_risk_quote(
        preview, (), arm=OURS_OS, risk_multiplier=1.0
    )
    full_quote = lower_component_recovery_risk_quote(
        preview,
        (_must_return_intent(),),
        arm=OURS_FULL,
        risk_multiplier=1.0,
    )

    assert os_quote.mean_seconds == pytest.approx(0.02)
    assert full_quote.mean_seconds == pytest.approx(0.1)
    # Feasibility remains governed by the same conservative support envelope.
    assert (os_quote.safety_lower_seconds, os_quote.safety_upper_seconds) == (
        0.0,
        2.0,
    )
    assert (full_quote.safety_lower_seconds, full_quote.safety_upper_seconds) == (
        0.0,
        2.0,
    )


def test_candidate_semantic_debt_changes_full_risk_only() -> None:
    preview = replace(
        _preview(),
        semantic_recovery_debt=PrivateInterval(0.0, 4.0),
    )
    os_quote = lower_component_recovery_risk_quote(
        preview, (), arm=OURS_OS, risk_multiplier=1.0
    )
    full_quote = lower_component_recovery_risk_quote(
        preview, (), arm=OURS_FULL, risk_multiplier=1.0
    )

    assert os_quote.mean_seconds == pytest.approx(0.02)
    assert full_quote.mean_seconds == pytest.approx(2.02)
    assert full_quote.safety_upper_seconds == pytest.approx(6.0)


def test_expected_semantic_debt_is_distinct_from_cold_safety_envelope() -> None:
    preview = replace(
        _preview(),
        semantic_recovery_debt=PrivateInterval(0.0, 4.0),
        semantic_recovery_expected_seconds=0.2,
        semantic_recovery_uncertainty_seconds=0.05,
    )
    os_quote = lower_component_recovery_risk_quote(
        preview, (), arm=OURS_OS, risk_multiplier=1.0
    )
    full_quote = lower_component_recovery_risk_quote(
        preview, (), arm=OURS_FULL, risk_multiplier=1.0
    )

    assert full_quote.mean_seconds - os_quote.mean_seconds == pytest.approx(0.2)
    assert full_quote.uncertainty_seconds - os_quote.uncertainty_seconds == pytest.approx(
        0.05
    )
    assert full_quote.safety_upper_seconds == pytest.approx(6.0)


def test_public_risk_quote_hides_component_native_state() -> None:
    public = lower_component_recovery_risk_quote(
        _preview(), (_must_return_intent(),), arm=OURS_FULL
    ).to_mapping()
    keys = " ".join(_walk_keys(public)).lower()

    assert "token" not in keys
    assert "session" not in keys
    assert "opaque_scope_digest" not in keys
    assert "resource_scope_id" not in keys
    assert public["native_extent_exposed"] is False
    assert public["native_recovery_class_exposed"] is False
    assert public["raw_scope_ids_exposed"] is False


def test_expected_quote_fails_closed_when_component_has_no_cost_model() -> None:
    quote = lower_component_recovery_risk_quote(
        _preview(with_expected_cost=False), (), arm=OURS_OS
    )

    assert quote.available is False
    assert quote.mean_seconds is None
    assert quote.safety_upper_seconds == 2.0
