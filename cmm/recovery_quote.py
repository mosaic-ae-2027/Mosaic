"""Lower private CMM recovery state into a component-neutral risk quote."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from ams import SemanticResidencyIntent
from cmm.quote import (
    OURS_FULL,
    OURS_OS,
    SHARED,
    PrivateRecoveryEffect,
    PrivateTargetBudgetPreview,
    lower_component_budget_quote,
)


class ComponentRecoveryRiskQuoteError(ValueError):
    pass


@dataclass(frozen=True)
class ComponentRecoveryRiskQuote:
    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    arm: str
    mean_seconds: float | None
    uncertainty_seconds: float | None
    risk_adjusted_seconds: float | None
    safety_lower_seconds: float
    safety_upper_seconds: float
    semantic_epoch: int
    physical_epoch: str
    status: str
    risk_multiplier: float

    @property
    def available(self) -> bool:
        return self.status == "EXPECTED_RECOVERY_COST_AVAILABLE"

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-recovery-risk-quote.v1",
            "component_instance_id": self.component_instance_id,
            "source_budget_bytes": self.source_budget_bytes,
            "target_budget_bytes": self.target_budget_bytes,
            "arm": self.arm,
            "mean_seconds": self.mean_seconds,
            "uncertainty_seconds": self.uncertainty_seconds,
            "risk_adjusted_seconds": self.risk_adjusted_seconds,
            "safety_interval_seconds": [
                self.safety_lower_seconds,
                self.safety_upper_seconds,
            ],
            "semantic_epoch": self.semantic_epoch,
            "physical_epoch": self.physical_epoch,
            "status": self.status,
            "available": self.available,
            "risk_multiplier": self.risk_multiplier,
            "native_recovery_class_exposed": False,
            "native_extent_exposed": False,
            "raw_scope_ids_exposed": False,
            "side_effects": False,
        }


def _intent_mean(intent: SemanticResidencyIntent, anonymous: float) -> float:
    confidence = float(intent.confidence)
    if intent.lifecycle == "COMPLETED":
        return 0.0
    if intent.return_class == "NEVER":
        return (1.0 - confidence) * anonymous
    if (
        intent.return_class == "MUST"
        and intent.frontier_relation == "BLOCKS_FRONTIER"
    ):
        return confidence * float(intent.root_weight) + (
            1.0 - confidence
        ) * anonymous
    # MAY/off-frontier does not replace the component's anonymous reuse prior.
    return anonymous


def _owner_estimate(
    effect: PrivateRecoveryEffect,
    intents: Mapping[str, SemanticResidencyIntent],
    *,
    arm: str,
) -> tuple[float, float, bool]:
    assert effect.anonymous_owner_mean is not None
    anonymous = float(effect.anonymous_owner_mean)
    anonymous_uncertainty = (
        float(effect.anonymous_owner_weight.upper)
        - float(effect.anonymous_owner_weight.lower)
    ) / 2.0
    if arm == OURS_OS or effect.ownership == SHARED:
        return anonymous, anonymous_uncertainty, False
    matched = [
        intents[scope]
        for scope in effect.opaque_scope_digests
        if scope in intents
    ]
    if not matched:
        return anonymous, anonymous_uncertainty, False
    anonymous_per_scope = anonymous / max(1, len(effect.opaque_scope_digests))
    mean = sum(_intent_mean(item, anonymous_per_scope) for item in matched)
    unmatched_count = len(effect.opaque_scope_digests) - len(matched)
    mean += unmatched_count * anonymous_per_scope
    uncertainty = sum(
        (1.0 - float(item.confidence)) * anonymous_per_scope
        for item in matched
    ) + unmatched_count * anonymous_uncertainty / max(
        1, len(effect.opaque_scope_digests)
    )
    return mean, uncertainty, True


def lower_component_recovery_risk_quote(
    preview: PrivateTargetBudgetPreview,
    intents: Sequence[SemanticResidencyIntent],
    *,
    arm: str,
    risk_multiplier: float = 2.0,
) -> ComponentRecoveryRiskQuote:
    """Lower expected recovery without exposing class, extent, or ownership."""

    if arm not in {OURS_OS, OURS_FULL}:
        raise ComponentRecoveryRiskQuoteError("unsupported recovery quote arm")
    beta = float(risk_multiplier)
    if not math.isfinite(beta) or beta < 0.0:
        raise ComponentRecoveryRiskQuoteError("risk multiplier is invalid")
    by_scope = {}
    for intent in intents:
        if intent.component_instance_id != preview.component_instance_id:
            raise ComponentRecoveryRiskQuoteError("intent component mismatch")
        if intent.opaque_scope_digest in by_scope:
            raise ComponentRecoveryRiskQuoteError("intent scope is duplicated")
        by_scope[intent.opaque_scope_digest] = intent
    safety = lower_component_budget_quote(preview, intents, arm=arm).quote
    missing = any(
        effect.expected_recovery_seconds is None
        or effect.recovery_uncertainty_seconds is None
        or effect.anonymous_owner_mean is None
        for effect in preview.recovery_effects
    )
    if missing:
        return ComponentRecoveryRiskQuote(
            component_instance_id=preview.component_instance_id,
            source_budget_bytes=preview.source_budget_bytes,
            target_budget_bytes=preview.target_budget_bytes,
            arm=arm,
            mean_seconds=None,
            uncertainty_seconds=None,
            risk_adjusted_seconds=None,
            safety_lower_seconds=safety.recovery_debt.lower,
            safety_upper_seconds=safety.recovery_debt.upper,
            semantic_epoch=preview.semantic_epoch,
            physical_epoch=preview.physical_epoch,
            status="EXPECTED_RECOVERY_COST_UNAVAILABLE",
            risk_multiplier=beta,
        )
    mean = 0.0
    uncertainty = 0.0
    for effect in preview.recovery_effects:
        owner_mean, owner_uncertainty, _ = _owner_estimate(
            effect, by_scope, arm=arm
        )
        recovery_mean = float(effect.expected_recovery_seconds)
        recovery_uncertainty = float(effect.recovery_uncertainty_seconds)
        mean += recovery_mean * owner_mean
        uncertainty += (
            recovery_uncertainty * owner_mean
            + recovery_mean * owner_uncertainty
        )
    # Semantic residency is lowered by the private component adapter as a
    # candidate-specific interval.  It is intentionally absent from Ours-OS;
    # adding it here makes the Ours-Full arm differ for the same physical cut
    # without exposing scope identities or native recovery classes.
    if arm == OURS_FULL:
        semantic = preview.semantic_recovery_debt
        semantic_mean = (
            float(preview.semantic_recovery_expected_seconds)
            if preview.semantic_recovery_expected_seconds is not None
            else (float(semantic.lower) + float(semantic.upper)) / 2.0
        )
        semantic_uncertainty = (
            float(preview.semantic_recovery_uncertainty_seconds)
            if preview.semantic_recovery_uncertainty_seconds is not None
            else (float(semantic.upper) - float(semantic.lower)) / 2.0
        )
        mean += semantic_mean
        uncertainty += semantic_uncertainty
    uncertainty = min(
        uncertainty,
        safety.recovery_debt.upper - safety.recovery_debt.lower,
    )
    risk_adjusted = min(
        safety.recovery_debt.upper,
        max(safety.recovery_debt.lower, mean + beta * uncertainty),
    )
    return ComponentRecoveryRiskQuote(
        component_instance_id=preview.component_instance_id,
        source_budget_bytes=preview.source_budget_bytes,
        target_budget_bytes=preview.target_budget_bytes,
        arm=arm,
        mean_seconds=mean,
        uncertainty_seconds=uncertainty,
        risk_adjusted_seconds=risk_adjusted,
        safety_lower_seconds=safety.recovery_debt.lower,
        safety_upper_seconds=safety.recovery_debt.upper,
        semantic_epoch=preview.semantic_epoch,
        physical_epoch=preview.physical_epoch,
        status="EXPECTED_RECOVERY_COST_AVAILABLE",
        risk_multiplier=beta,
    )
