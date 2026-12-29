"""Lower KVCached state into the component-neutral budget-quote contract.

This module is intentionally allowed to understand KVCached's exact shrink
preview, token extents, backend session scopes, and recomputation classes.  It
must be imported by a component process or CMM service, never by
the generic GMM allocator.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Mapping, Sequence

from cmm.recovery_contract import (
    SCOPE_ATTRIBUTED,
    adapt_kvcached_recovery_preview,
)
from gmm.online.contracts import (
    FEASIBLE,
    UNKNOWN,
)
from ams import make_opaque_scope_digest
from cmm.quote import (
    SCOPED,
    SHARED,
    PrivateInterval,
    PrivateRecoveryEffect,
    PrivateTargetBudgetPreview,
)
from cmm.recovery_cost import (
    RecoveryCostPrior,
    RecoveryOutcomeObservation,
    estimate_online_recovery_cost,
)
from cmm.recovery import RecoveryTimeEnvelope


@dataclass(frozen=True)
class AnonymousScopeReuseEvidence:
    """CMM-only reuse exposure for the Ours-OS arm.

    This evidence may come from recency, observed session reuse, or another
    component-local OS statistic.  It cannot use AMS lifecycle/return state.
    """

    resource_scope_id: str
    owner_weight: PrivateInterval
    finished_at_monotonic_ns: int
    expected_owner_weight: float | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.resource_scope_id, str) or not self.resource_scope_id:
            raise ValueError("resource_scope_id must be nonempty")
        if (
            not isinstance(self.finished_at_monotonic_ns, int)
            or isinstance(self.finished_at_monotonic_ns, bool)
            or self.finished_at_monotonic_ns < 0
        ):
            raise ValueError("finished_at_monotonic_ns must be nonnegative")
        if self.expected_owner_weight is not None and not (
            self.owner_weight.lower
            <= float(self.expected_owner_weight)
            <= self.owner_weight.upper
        ):
            raise ValueError(
                "expected_owner_weight must lie inside owner_weight"
            )


def close_discard_only_recovery_envelopes(
    recovery_envelopes: Mapping[
        tuple[str, str, str], RecoveryTimeEnvelope
    ],
) -> Mapping[tuple[str, str, str], RecoveryTimeEnvelope]:
    """Close the KVCached recovery domain for a no-HiCache deployment.

    Existing KVCached calibration for
    ``HOST_ELIGIBLE_WITH_DISCARD_FALLBACK`` deliberately measures the
    discard/recompute fallback and uses it as the class upper bound.  When a
    live no-HiCache preview reports ``DISCARD_ONLY``, the same calibrated path
    is therefore applicable.  This component-private proof is admitted only
    for zero-lower envelopes; a positive lower bound would require a separate
    dominance argument and remains unavailable.
    """

    result = dict(recovery_envelopes)
    for key, envelope in tuple(result.items()):
        component, recovery_class, extent_unit = key
        if recovery_class != "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK":
            continue
        discard_key = (component, "DISCARD_ONLY", extent_unit)
        if discard_key in result:
            continue
        if (
            float(envelope.fixed_lower_seconds) != 0.0
            or float(envelope.per_extent_lower_seconds) != 0.0
        ):
            continue
        proof = {
            "schema_version": "ame.kvcached-discard-envelope-closure.v1",
            "source_calibration_digest": envelope.calibration_digest,
            "component_id": component,
            "extent_unit": extent_unit,
            "source_class": recovery_class,
            "target_class": "DISCARD_ONLY",
            "reason": "CALIBRATED_DISCARD_RECOMPUTE_FALLBACK_IS_LIVE_PATH",
        }
        digest = hashlib.sha256(
            json.dumps(
                proof, sort_keys=True, separators=(",", ":")
            ).encode()
        ).hexdigest()
        result[discard_key] = RecoveryTimeEnvelope(
            component_id=component,
            recovery_class="DISCARD_ONLY",
            extent_unit=extent_unit,
            calibration_digest=digest,
            minimum_extent=envelope.minimum_extent,
            maximum_extent=envelope.maximum_extent,
            fixed_lower_seconds=envelope.fixed_lower_seconds,
            fixed_upper_seconds=envelope.fixed_upper_seconds,
            per_extent_lower_seconds=envelope.per_extent_lower_seconds,
            per_extent_upper_seconds=envelope.per_extent_upper_seconds,
            calibration_horizon_seconds=(
                envelope.calibration_horizon_seconds
            ),
            below_minimum_policy=envelope.below_minimum_policy,
            above_maximum_policy=envelope.above_maximum_policy,
        )
    return result


def _sum_intervals(values: Sequence[PrivateInterval]) -> PrivateInterval:
    return PrivateInterval(
        sum(float(item.lower) for item in values),
        sum(float(item.upper) for item in values),
    )


def build_kvcached_private_preview(
    *,
    component_instance_id: str,
    source_budget_bytes: int,
    raw_recovery_preview: Mapping[str, object],
    service_work: PrivateInterval,
    service_rate: PrivateInterval,
    service_horizon_seconds: float,
    transition_seconds: PrivateInterval,
    recovery_envelopes: Mapping[
        tuple[str, str, str], RecoveryTimeEnvelope
    ],
    anonymous_reuse_evidence: Sequence[AnonymousScopeReuseEvidence],
    confidence: float,
    semantic_epoch: int,
    cut_monotonic_ns: int,
    latest_service_observation_finished_monotonic_ns: int,
    recovery_cost_priors: Mapping[
        tuple[str, str, str], RecoveryCostPrior
    ] | None = None,
    recovery_outcome_observations: Sequence[
        RecoveryOutcomeObservation
    ] = (),
    semantic_recovery_debt: PrivateInterval = PrivateInterval(0.0, 0.0),
) -> PrivateTargetBudgetPreview:
    """Lower a KVCached exact preview into the shared private preview form."""

    normalized = adapt_kvcached_recovery_preview(
        component_id=component_instance_id,
        preview=raw_recovery_preview,
    )
    evidence = {}
    for item in anonymous_reuse_evidence:
        if item.resource_scope_id in evidence:
            raise ValueError("anonymous reuse evidence repeats a scope")
        if item.finished_at_monotonic_ns > cut_monotonic_ns:
            raise ValueError("anonymous reuse evidence completed after the cut")
        evidence[item.resource_scope_id] = item

    feasibility = FEASIBLE
    effects = []
    latest = int(latest_service_observation_finished_monotonic_ns)
    for item in evidence.values():
        latest = max(latest, int(item.finished_at_monotonic_ns))
    for group in normalized.groups:
        envelope = recovery_envelopes.get(
            (
                component_instance_id,
                group.recovery_class,
                group.extent_unit,
            )
        )
        if envelope is None or not envelope.covers(group.extent_value):
            # The candidate will be non-admitted.  [0, H] remains a finite
            # diagnostic interval but is not used to select this candidate.
            recovery = PrivateInterval(0.0, float(service_horizon_seconds))
            feasibility = UNKNOWN
        else:
            lower, upper = envelope.recovery_seconds(group.extent_value)
            recovery = PrivateInterval(lower, upper)

        raw_scopes = tuple(group.resource_scope_ids)
        if group.residency_semantics == SCOPE_ATTRIBUTED and raw_scopes:
            ownership = SCOPED
            opaque_scopes = tuple(
                make_opaque_scope_digest(component_instance_id, scope)
                for scope in raw_scopes
            )
            anonymous_weights = [
                evidence[scope].owner_weight
                if scope in evidence
                else PrivateInterval(0.0, 1.0)
                for scope in raw_scopes
            ]
            anonymous_means = [
                (
                    float(evidence[scope].expected_owner_weight)
                    if scope in evidence
                    and evidence[scope].expected_owner_weight is not None
                    else (
                        float(evidence[scope].owner_weight.lower)
                        + float(evidence[scope].owner_weight.upper)
                    )
                    / 2.0
                    if scope in evidence
                    else 0.5
                )
                for scope in raw_scopes
            ]
        else:
            # Unattributed native state cannot be made dead by absence of an
            # AMS scope.  Charge it as shared physical state in both arms.
            ownership = SHARED
            opaque_scopes = ()
            anonymous_weights = [PrivateInterval(1.0, 1.0)]
            anonymous_means = [1.0]
        expected_recovery = None
        recovery_uncertainty = None
        prior = (recovery_cost_priors or {}).get(
            (
                component_instance_id,
                group.recovery_class,
                group.extent_unit,
            )
        )
        if prior is not None:
            estimate = estimate_online_recovery_cost(
                prior,
                recovery_outcome_observations,
                target_extent_value=group.extent_value,
                cut_monotonic_ns=cut_monotonic_ns,
            )
            expected_recovery = estimate.mean_seconds
            recovery_uncertainty = estimate.uncertainty_seconds
            latest = max(
                latest,
                estimate.latest_observation_finished_monotonic_ns,
            )
        effects.append(
            PrivateRecoveryEffect(
                effect_digest=group.state_group_digest,
                ownership=ownership,
                recovery_seconds=recovery,
                anonymous_owner_weight=_sum_intervals(anonymous_weights),
                opaque_scope_digests=opaque_scopes,
                expected_recovery_seconds=expected_recovery,
                recovery_uncertainty_seconds=recovery_uncertainty,
                anonymous_owner_mean=(
                    sum(anonymous_means)
                    if expected_recovery is not None
                    else None
                ),
            )
        )

    return PrivateTargetBudgetPreview(
        component_instance_id=component_instance_id,
        source_budget_bytes=source_budget_bytes,
        target_budget_bytes=normalized.target_budget_bytes,
        service_work=service_work,
        service_rate=service_rate,
        service_horizon_seconds=service_horizon_seconds,
        recovery_effects=tuple(effects),
        transition_seconds=transition_seconds,
        feasibility=feasibility,
        exact_effect_set=(normalized.status in {"NOOP", "EXACT_EVICTABLE_ONLY"}),
        confidence=confidence,
        semantic_epoch=semantic_epoch,
        physical_epoch=normalized.source_state_digest,
        cut_monotonic_ns=cut_monotonic_ns,
        latest_observation_finished_monotonic_ns=latest,
        semantic_recovery_debt=semantic_recovery_debt,
    )
