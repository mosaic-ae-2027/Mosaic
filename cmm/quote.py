"""CMM-local lowering from native previews to closed budget quotes.

The types in this module live behind the GMM boundary.  A CMM may populate a
``PrivateTargetBudgetPreview`` using tokens, pages, clusters, model residency,
or any other native mechanism, but only the resulting ``ComponentBudgetQuote``
is returned to the global allocator.

The lowering deliberately separates three authorities:

* OS-only service work and rate determine current-frontier service debt;
* AMS intents may add exact serialized successor service and condition
  target-specific recovery debt;
* component-local action observations determine transition cost.

This makes Ours-OS versus Ours-Full a one-factor ablation: both arms share the
same physical observations, transition, candidates, allocator, and actuator.
They differ only in whether exact AMS successor/residency facts are lowered by
the component adapter into the same public seconds-based quote schema.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

from gmm.online.contracts import (
    BOUNDED,
    EXACT,
    FEASIBLE,
    INFEASIBLE,
    OBJECTIVE_UNIT,
    UNKNOWN,
    ComponentBudgetQuote,
    ObjectiveInterval,
)
from ams import SemanticResidencyIntent


class ComponentLocalQuoteError(ValueError):
    """Raised when a private preview cannot certify a public quote."""


OURS_OS = "OURS_OS"
OURS_FULL = "OURS_FULL"
SCOPED = "SCOPED"
SHARED = "SHARED"
_ARMS = {OURS_OS, OURS_FULL}
_OWNERSHIP = {SCOPED, SHARED}


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ComponentLocalQuoteError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        qualifier = " and nonnegative" if nonnegative else ""
        raise ComponentLocalQuoteError(f"{name} must be finite{qualifier}")
    return result


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ComponentLocalQuoteError(f"{name} must be a positive integer")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ComponentLocalQuoteError(
            f"{name} must be a nonnegative integer"
        )
    return value


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ComponentLocalQuoteError(f"{name} must be a nonempty string")
    return value


def _sha256(name: str, value: Any) -> str:
    result = _text(name, value)
    if len(result) != 64 or any(ch not in "0123456789abcdef" for ch in result):
        raise ComponentLocalQuoteError(f"{name} must be a SHA-256 digest")
    return result


def _digest(value: Any) -> str:
    try:
        payload = json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise ComponentLocalQuoteError(
            "private effect preimage must be finite canonical JSON"
        ) from exc
    return hashlib.sha256(payload.encode()).hexdigest()


@dataclass(frozen=True)
class PrivateInterval:
    """A component-private nonnegative scalar interval."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        lower = _finite("private interval lower", self.lower, nonnegative=True)
        upper = _finite("private interval upper", self.upper, nonnegative=True)
        if lower > upper:
            raise ComponentLocalQuoteError("private interval is inverted")

    @property
    def is_point(self) -> bool:
        return math.isclose(
            float(self.lower), float(self.upper), rel_tol=0.0, abs_tol=0.0
        )

    def to_private_mapping(self) -> Mapping[str, float]:
        return {"lower": float(self.lower), "upper": float(self.upper)}


@dataclass(frozen=True)
class PrivateRecoveryEffect:
    """One physically deduplicated target-specific recovery effect.

    ``opaque_scope_digests`` are private join keys.  They never appear in the
    public quote.  ``anonymous_owner_weight`` is the component's OS-only reuse
    estimate and is used by both arms for shared state or missing AMS evidence.
    """

    effect_digest: str
    ownership: str
    recovery_seconds: PrivateInterval
    anonymous_owner_weight: PrivateInterval
    opaque_scope_digests: Tuple[str, ...] = ()
    expected_recovery_seconds: float | None = None
    recovery_uncertainty_seconds: float | None = None
    anonymous_owner_mean: float | None = None

    def __post_init__(self) -> None:
        _sha256("effect_digest", self.effect_digest)
        if self.ownership not in _OWNERSHIP:
            raise ComponentLocalQuoteError("unsupported recovery ownership")
        scopes = tuple(self.opaque_scope_digests)
        if len(scopes) != len(set(scopes)):
            raise ComponentLocalQuoteError("effect scopes must be deduplicated")
        for scope in scopes:
            _sha256("opaque_scope_digest", scope)
        if self.ownership == SCOPED and not scopes:
            raise ComponentLocalQuoteError("scoped recovery requires a scope")
        if self.ownership == SHARED and scopes:
            raise ComponentLocalQuoteError(
                "shared recovery cannot claim private scopes"
            )
        optional = (
            self.expected_recovery_seconds,
            self.recovery_uncertainty_seconds,
            self.anonymous_owner_mean,
        )
        if any(item is not None for item in optional):
            if any(item is None for item in optional):
                raise ComponentLocalQuoteError(
                    "expected recovery requires mean, uncertainty, and owner mean"
                )
            expected = _finite(
                "expected recovery seconds",
                self.expected_recovery_seconds,
                nonnegative=True,
            )
            uncertainty = _finite(
                "recovery uncertainty seconds",
                self.recovery_uncertainty_seconds,
                nonnegative=True,
            )
            owner_mean = _finite(
                "anonymous owner mean",
                self.anonymous_owner_mean,
                nonnegative=True,
            )
            if not self.recovery_seconds.lower <= expected <= self.recovery_seconds.upper:
                raise ComponentLocalQuoteError(
                    "expected recovery must lie inside the safety envelope"
                )
            if uncertainty > self.recovery_seconds.upper:
                raise ComponentLocalQuoteError(
                    "recovery uncertainty exceeds the safety envelope"
                )
            if not (
                self.anonymous_owner_weight.lower
                <= owner_mean
                <= self.anonymous_owner_weight.upper
            ):
                raise ComponentLocalQuoteError(
                    "anonymous owner mean must lie inside its support"
                )

    def to_private_mapping(self) -> Mapping[str, Any]:
        return {
            "effect_digest": self.effect_digest,
            "ownership": self.ownership,
            "recovery_seconds": self.recovery_seconds.to_private_mapping(),
            "anonymous_owner_weight": (
                self.anonymous_owner_weight.to_private_mapping()
            ),
            "opaque_scope_digests": list(self.opaque_scope_digests),
            "expected_recovery_seconds": self.expected_recovery_seconds,
            "recovery_uncertainty_seconds": self.recovery_uncertainty_seconds,
            "anonymous_owner_mean": self.anonymous_owner_mean,
        }


@dataclass(frozen=True)
class PrivateTargetBudgetPreview:
    """Read-only component-local preview for one target byte budget.

    ``service_work`` is root-equivalent work already admitted or queued under
    the target. ``service_rate`` is its causal online drain-rate envelope in
    root-equivalents per second.  Native adapters decide how pages, batches,
    queries, or requests map to these private root-equivalents.
    """

    component_instance_id: str
    source_budget_bytes: int
    target_budget_bytes: int
    service_work: PrivateInterval
    service_rate: PrivateInterval
    service_horizon_seconds: float
    recovery_effects: Tuple[PrivateRecoveryEffect, ...]
    transition_seconds: PrivateInterval
    feasibility: str
    exact_effect_set: bool
    confidence: float
    semantic_epoch: int
    physical_epoch: str
    cut_monotonic_ns: int
    latest_observation_finished_monotonic_ns: int
    side_effects: bool = False
    service_semantic_conditioned: bool = False
    # Candidate-specific semantic residency debt is produced by the private
    # component adapter. It is separate from native recovery effects: the
    # Ours-OS arm ignores it, while Ours-Full may lower it into the common
    # root-seconds quote. The default preserves legacy OS-only adapters.
    semantic_recovery_debt: PrivateInterval = PrivateInterval(0.0, 0.0)
    # Fraction of transition wall time during which the component's budget
    # change prevents useful progress on the shared execution path.  This is
    # deliberately component-neutral: a CMM may learn it from local action
    # observations without exposing whether the cause was a copy, eviction,
    # allocator barrier, or another native mechanism.  The global lowering
    # layer uses it only to convert wall time into root-flow-time.
    shared_execution_stall_fraction: PrivateInterval = PrivateInterval(0.0, 0.0)
    # Optional point estimate used for ranking.  The interval above remains
    # the safety certificate; keeping these separate prevents a conservative
    # cold envelope from being silently treated as a probability mean.
    semantic_recovery_expected_seconds: float | None = None
    semantic_recovery_uncertainty_seconds: float | None = None

    def __post_init__(self) -> None:
        _text("component_instance_id", self.component_instance_id)
        _nonnegative_int("source_budget_bytes", self.source_budget_bytes)
        _nonnegative_int("target_budget_bytes", self.target_budget_bytes)
        horizon = _finite(
            "service_horizon_seconds",
            self.service_horizon_seconds,
            nonnegative=True,
        )
        if horizon <= 0.0:
            raise ComponentLocalQuoteError(
                "service horizon must be positive"
            )
        if self.service_rate.lower <= 0.0:
            raise ComponentLocalQuoteError(
                "service-rate lower bound must be positive"
            )
        if self.feasibility not in {FEASIBLE, INFEASIBLE, UNKNOWN}:
            raise ComponentLocalQuoteError("unsupported feasibility")
        confidence = _finite("confidence", self.confidence, nonnegative=True)
        if confidence > 1.0:
            raise ComponentLocalQuoteError("confidence must lie in [0, 1]")
        _nonnegative_int("semantic_epoch", self.semantic_epoch)
        _text("physical_epoch", self.physical_epoch)
        cut = _positive_int("cut_monotonic_ns", self.cut_monotonic_ns)
        latest = _nonnegative_int(
            "latest_observation_finished_monotonic_ns",
            self.latest_observation_finished_monotonic_ns,
        )
        if latest > cut:
            raise ComponentLocalQuoteError(
                "a quote cannot consume an observation completed after its cut"
            )
        if self.side_effects:
            raise ComponentLocalQuoteError("a preview must be read-only")
        if self.service_semantic_conditioned:
            raise ComponentLocalQuoteError(
                "PL may not alter the shared Ours-OS service projection"
            )
        if not isinstance(self.semantic_recovery_debt, PrivateInterval):
            raise ComponentLocalQuoteError(
                "semantic recovery debt must be a private interval"
            )
        if not isinstance(self.shared_execution_stall_fraction, PrivateInterval):
            raise ComponentLocalQuoteError(
                "shared execution stall fraction must be a private interval"
            )
        if self.shared_execution_stall_fraction.upper > 1.0:
            raise ComponentLocalQuoteError(
                "shared execution stall fraction must lie in [0, 1]"
            )
        semantic_expected = self.semantic_recovery_expected_seconds
        semantic_uncertainty = self.semantic_recovery_uncertainty_seconds
        if (semantic_expected is None) != (semantic_uncertainty is None):
            raise ComponentLocalQuoteError(
                "semantic recovery expectation and uncertainty must be paired"
            )
        if semantic_expected is not None:
            expected = _finite(
                "semantic recovery expected seconds",
                semantic_expected,
                nonnegative=True,
            )
            uncertainty = _finite(
                "semantic recovery uncertainty seconds",
                semantic_uncertainty,
                nonnegative=True,
            )
            if not (
                self.semantic_recovery_debt.lower
                <= expected
                <= self.semantic_recovery_debt.upper
            ):
                raise ComponentLocalQuoteError(
                    "semantic recovery expectation lies outside its safety interval"
                )
            if uncertainty > self.semantic_recovery_debt.upper:
                raise ComponentLocalQuoteError(
                    "semantic recovery uncertainty exceeds its safety interval"
                )
        digests = [item.effect_digest for item in self.recovery_effects]
        if len(digests) != len(set(digests)):
            raise ComponentLocalQuoteError(
                "recovery effects must be physically deduplicated"
            )

    @property
    def private_effect_set_digest(self) -> str:
        return _digest(
            {
                "schema_version": "ame.private-target-budget-preview.v1",
                "component_instance_id": self.component_instance_id,
                "source_budget_bytes": self.source_budget_bytes,
                "target_budget_bytes": self.target_budget_bytes,
                "recovery_effects": [
                    item.to_private_mapping()
                    for item in sorted(
                        self.recovery_effects,
                        key=lambda item: item.effect_digest,
                    )
                ],
                "semantic_recovery_debt": (
                    self.semantic_recovery_debt.to_private_mapping()
                ),
                "shared_execution_stall_fraction": (
                    self.shared_execution_stall_fraction.to_private_mapping()
                ),
                "semantic_recovery_expected_seconds": (
                    self.semantic_recovery_expected_seconds
                ),
                "semantic_recovery_uncertainty_seconds": (
                    self.semantic_recovery_uncertainty_seconds
                ),
                "semantic_epoch": self.semantic_epoch,
                "physical_epoch": self.physical_epoch,
            }
        )


@dataclass(frozen=True)
class ComponentLocalQuoteCertificate:
    """Private pre-commit certificate retained by the component adapter."""

    quote: ComponentBudgetQuote
    arm: str
    private_effect_set_digest: str
    recovery_effect_count: int
    semantically_matched_effect_count: int
    positive_recovery_lower_effect_count: int

    def authorize_refreshed_preview(
        self, refreshed: PrivateTargetBudgetPreview
    ) -> str:
        if refreshed.component_instance_id != self.quote.component_instance_id:
            return "COMPONENT_MISMATCH"
        if refreshed.target_budget_bytes != self.quote.target_budget_bytes:
            return "TARGET_BUDGET_MISMATCH"
        if refreshed.semantic_epoch != self.quote.semantic_epoch:
            return "SEMANTIC_EPOCH_CHANGED"
        if refreshed.physical_epoch != self.quote.physical_epoch:
            return "PHYSICAL_EPOCH_CHANGED"
        if refreshed.private_effect_set_digest != self.private_effect_set_digest:
            return "PRIVATE_EFFECT_SET_CHANGED"
        return "CERTIFIED_EQUIVALENT_EFFECT_SET"


def _service_debt(preview: PrivateTargetBudgetPreview) -> PrivateInterval:
    lower = float(preview.service_work.lower) / float(preview.service_rate.upper)
    upper = float(preview.service_work.upper) / float(preview.service_rate.lower)
    horizon = float(preview.service_horizon_seconds)
    return PrivateInterval(min(lower, horizon), min(upper, horizon))


def _intent_owner_interval(intent: SemanticResidencyIntent) -> PrivateInterval:
    weight = float(intent.root_weight)
    confidence = float(intent.confidence)
    if intent.lifecycle == "COMPLETED":
        return PrivateInterval(0.0, 0.0)
    if intent.return_class == "NEVER":
        return PrivateInterval(0.0, (1.0 - confidence) * weight)
    if intent.return_class == "MUST":
        lower = confidence * weight
        if intent.frontier_relation == "OFF_FRONTIER":
            lower = 0.0
        return PrivateInterval(lower, weight)
    # MAY is deliberately not converted into an unjustified point estimate.
    return PrivateInterval(0.0, weight)


def _add(left: PrivateInterval, right: PrivateInterval) -> PrivateInterval:
    return PrivateInterval(left.lower + right.lower, left.upper + right.upper)


def _multiply(left: PrivateInterval, right: PrivateInterval) -> PrivateInterval:
    return PrivateInterval(left.lower * right.lower, left.upper * right.upper)


def _full_owner_interval(
    effect: PrivateRecoveryEffect,
    intents: Mapping[str, SemanticResidencyIntent],
) -> tuple[PrivateInterval, Sequence[SemanticResidencyIntent]]:
    if effect.ownership == SHARED:
        return effect.anonymous_owner_weight, ()
    matched = [
        intents[scope]
        for scope in effect.opaque_scope_digests
        if scope in intents
    ]
    if not matched:
        # Missing semantic evidence must not be interpreted as dead state.
        return effect.anonymous_owner_weight, ()
    result = PrivateInterval(0.0, 0.0)
    for intent in matched:
        result = _add(result, _intent_owner_interval(intent))
    return result, tuple(matched)


def lower_component_budget_quote(
    preview: PrivateTargetBudgetPreview,
    intents: Sequence[SemanticResidencyIntent],
    *,
    arm: str,
) -> ComponentLocalQuoteCertificate:
    """Lower one private preview without exposing its native effect set."""

    if arm not in _ARMS:
        raise ComponentLocalQuoteError("unsupported quote arm")
    by_scope: dict[str, SemanticResidencyIntent] = {}
    for intent in intents:
        if intent.component_instance_id != preview.component_instance_id:
            raise ComponentLocalQuoteError("intent component mismatch")
        if intent.semantic_epoch > preview.semantic_epoch:
            raise ComponentLocalQuoteError(
                "preview semantic epoch precedes an input intent"
            )
        if intent.opaque_scope_digest in by_scope:
            raise ComponentLocalQuoteError("duplicate semantic scope")
        by_scope[intent.opaque_scope_digest] = intent

    service = _service_debt(preview)
    recovery = (
        preview.semantic_recovery_debt
        if arm == OURS_FULL
        else PrivateInterval(0.0, 0.0)
    )
    matched_intents: list[SemanticResidencyIntent] = []
    matched_effect_count = 0
    for effect in preview.recovery_effects:
        if arm == OURS_OS:
            owner = effect.anonymous_owner_weight
        else:
            owner, matched = _full_owner_interval(effect, by_scope)
            matched_intents.extend(matched)
            matched_effect_count += bool(matched)
        recovery = _add(
            recovery,
            _multiply(effect.recovery_seconds, owner),
        )

    confidence = float(preview.confidence)
    if arm == OURS_FULL and matched_intents:
        confidence = min(
            confidence,
            *(float(item.confidence) for item in matched_intents),
        )
    point_quote = all(
        item.is_point
        for item in (service, recovery, preview.transition_seconds)
    )
    exactness = EXACT if preview.exact_effect_set and point_quote else BOUNDED
    quote = ComponentBudgetQuote(
        component_instance_id=preview.component_instance_id,
        source_budget_bytes=preview.source_budget_bytes,
        target_budget_bytes=preview.target_budget_bytes,
        service_debt=ObjectiveInterval(
            service.lower, service.upper, unit=OBJECTIVE_UNIT
        ),
        recovery_debt=ObjectiveInterval(
            recovery.lower, recovery.upper, unit=OBJECTIVE_UNIT
        ),
        transition_cost=ObjectiveInterval(
            preview.transition_seconds.lower,
            preview.transition_seconds.upper,
            unit=OBJECTIVE_UNIT,
        ),
        feasibility=preview.feasibility,
        exactness=exactness,
        confidence=confidence,
        semantic_epoch=preview.semantic_epoch,
        physical_epoch=preview.physical_epoch,
        private_effect_set_digest=preview.private_effect_set_digest,
    )
    return ComponentLocalQuoteCertificate(
        quote=quote,
        arm=arm,
        private_effect_set_digest=preview.private_effect_set_digest,
        recovery_effect_count=len(preview.recovery_effects),
        semantically_matched_effect_count=matched_effect_count,
        positive_recovery_lower_effect_count=sum(
            item.recovery_seconds.lower > 0.0
            for item in preview.recovery_effects
        ),
    )
