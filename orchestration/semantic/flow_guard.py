"""Component-neutral semantic-flow guard for AME budget actions."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping


EPSILON = 1e-12
LAST_COMMITTED_PLACEMENT = "LAST_COMMITTED_PLACEMENT"
LATEST_NONZERO_SEMANTIC_TRANSITION = "LATEST_NONZERO_SEMANTIC_TRANSITION"


class SemanticFlowGuardError(ValueError):
    pass


def normalized_progress(frontier: Mapping[str, Any]) -> Mapping[str, float]:
    """Project an AME frontier onto the distribution of live root progress."""

    raw = frontier.get("progress_mass")
    if not isinstance(raw, Mapping):
        raise SemanticFlowGuardError("frontier progress_mass is required")
    progress: dict[str, float] = {}
    for component, value in raw.items():
        mass = float(value)
        if not isinstance(component, str) or not component or not math.isfinite(mass):
            raise SemanticFlowGuardError("invalid progress mass")
        if mass < 0.0:
            raise SemanticFlowGuardError("progress mass must be nonnegative")
        progress[component] = mass
    total = sum(progress.values())
    if total <= 0.0:
        raise SemanticFlowGuardError("progress mass must be nonempty")
    return {component: mass / total for component, mass in sorted(progress.items())}


def flow_alignment(
    *,
    previous_progress: Mapping[str, float],
    current_progress: Mapping[str, float],
    source_budgets: Mapping[str, Any],
    target_budgets: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Return the dimensionless inner product of semantic and budget motion."""

    components = sorted(
        set(previous_progress)
        | set(current_progress)
        | set(source_budgets)
        | set(target_budgets)
    )
    if set(source_budgets) != set(target_budgets):
        raise SemanticFlowGuardError("budget component domains differ")
    pool = sum(int(value) for value in source_budgets.values())
    if pool <= 0 or sum(int(value) for value in target_budgets.values()) != pool:
        raise SemanticFlowGuardError("action must conserve a positive pool")
    semantic_delta = {
        component: float(current_progress.get(component, 0.0))
        - float(previous_progress.get(component, 0.0))
        for component in components
    }
    budget_delta_fraction = {
        component: (
            int(target_budgets.get(component, 0))
            - int(source_budgets.get(component, 0))
        )
        / pool
        for component in components
    }
    score = sum(
        semantic_delta[component] * budget_delta_fraction[component]
        for component in components
    )
    if score > EPSILON:
        verdict = "ALIGNED_WITH_OBSERVED_SEMANTIC_FLOW"
    elif score < -EPSILON:
        verdict = "OPPOSES_OBSERVED_SEMANTIC_FLOW"
    else:
        verdict = "NO_DIRECTIONAL_SEMANTIC_EVIDENCE"
    return {
        "alignment_score": score,
        "verdict": verdict,
        "semantic_progress_delta": semantic_delta,
        "budget_delta_fraction": budget_delta_fraction,
    }


@dataclass(frozen=True)
class SemanticFlowGuardDecision:
    alignment_score: float | None
    verdict: str
    suppress_action: bool
    reason: str
    normalized_progress: Mapping[str, float]
    reference_progress: Mapping[str, float] | None
    semantic_progress_delta: Mapping[str, float] | None
    budget_delta_fraction: Mapping[str, float] | None
    incumbent_service_safe: bool
    reference_policy: str
    directional_evidence_required: bool
    directional_transition_mass: float
    minimum_directional_transition_mass: float

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.semantic-flow-guard-decision.v1",
            "alignment_score": self.alignment_score,
            "verdict": self.verdict,
            "suppress_action": self.suppress_action,
            "reason": self.reason,
            "normalized_progress": self.normalized_progress,
            "reference_progress": self.reference_progress,
            "semantic_progress_delta": self.semantic_progress_delta,
            "budget_delta_fraction": self.budget_delta_fraction,
            "incumbent_service_safe": self.incumbent_service_safe,
            "reference_policy": self.reference_policy,
            "directional_evidence_required": (
                self.directional_evidence_required
            ),
            "directional_transition_mass": self.directional_transition_mass,
            "minimum_directional_transition_mass": (
                self.minimum_directional_transition_mass
            ),
            "future_trace_suffix_used": False,
            "component_native_state_used": False,
            "component_type_used": False,
        }


class SemanticFlowGuard:
    """Veto actions opposed to a selected closed semantic-flow reference."""

    def __init__(
        self,
        *,
        reference_policy: str = LAST_COMMITTED_PLACEMENT,
        require_directional_evidence: bool = False,
        minimum_directional_transition_mass: float = 0.0,
    ) -> None:
        if reference_policy not in {
            LAST_COMMITTED_PLACEMENT,
            LATEST_NONZERO_SEMANTIC_TRANSITION,
        }:
            raise SemanticFlowGuardError("unknown semantic-flow reference policy")
        minimum_mass = float(minimum_directional_transition_mass)
        if not math.isfinite(minimum_mass) or minimum_mass < 0.0:
            raise SemanticFlowGuardError(
                "minimum directional transition mass must be nonnegative"
            )
        self._reference_progress: Mapping[str, float] | None = None
        self._last_observed_progress: Mapping[str, float] | None = None
        self._last_observed_mass: Mapping[str, float] | None = None
        self._momentum_delta: Mapping[str, float] | None = None
        self._momentum_transition_mass = 0.0
        self.reference_policy = reference_policy
        self.require_directional_evidence = require_directional_evidence
        self.minimum_directional_transition_mass = minimum_mass

    def observe(
        self,
        *,
        frontier: Mapping[str, Any],
        source_budgets: Mapping[str, Any],
        target_budgets: Mapping[str, Any],
        incumbent_service_safe: bool,
    ) -> SemanticFlowGuardDecision:
        current = normalized_progress(frontier)
        raw_current = {
            str(component): float(value)
            for component, value in (frontier.get("progress_mass") or {}).items()
        }
        if self._reference_progress is None:
            self._last_observed_progress = current
            self._last_observed_mass = raw_current
            return SemanticFlowGuardDecision(
                alignment_score=None,
                verdict="INITIAL_PHYSICAL_PLACEMENT",
                suppress_action=False,
                reason="NO_COMMITTED_SEMANTIC_REFERENCE",
                normalized_progress=current,
                reference_progress=None,
                semantic_progress_delta=None,
                budget_delta_fraction=None,
                incumbent_service_safe=incumbent_service_safe,
                reference_policy=self.reference_policy,
                directional_evidence_required=(
                    self.require_directional_evidence
                ),
                directional_transition_mass=0.0,
                minimum_directional_transition_mass=(
                    self.minimum_directional_transition_mass
                ),
            )
        reference_progress = self._reference_progress
        if self.reference_policy == LATEST_NONZERO_SEMANTIC_TRANSITION:
            previous_observed = self._last_observed_progress or current
            components = sorted(set(previous_observed) | set(current))
            local_delta = {
                component: float(current.get(component, 0.0))
                - float(previous_observed.get(component, 0.0))
                for component in components
            }
            if any(abs(value) > EPSILON for value in local_delta.values()):
                previous_mass = self._last_observed_mass or raw_current
                mass_components = sorted(set(previous_mass) | set(raw_current))
                raw_delta = {
                    component: float(raw_current.get(component, 0.0))
                    - float(previous_mass.get(component, 0.0))
                    for component in mass_components
                }
                transferred_mass = min(
                    sum(max(value, 0.0) for value in raw_delta.values()),
                    sum(max(-value, 0.0) for value in raw_delta.values()),
                )
                same_direction = bool(
                    self._momentum_delta is not None
                    and sum(
                        float(self._momentum_delta.get(component, 0.0))
                        * float(local_delta.get(component, 0.0))
                        for component in set(self._momentum_delta) | set(local_delta)
                    )
                    > EPSILON
                )
                if same_direction:
                    self._momentum_delta = {
                        component: float(
                            self._momentum_delta.get(component, 0.0)
                        )
                        + float(local_delta.get(component, 0.0))
                        for component in sorted(
                            set(self._momentum_delta) | set(local_delta)
                        )
                    }
                    self._momentum_transition_mass += transferred_mass
                else:
                    self._momentum_delta = local_delta
                    self._momentum_transition_mass = transferred_mass
            self._last_observed_progress = current
            self._last_observed_mass = raw_current
            reference_progress = previous_observed
            if self._momentum_delta is None:
                alignment = flow_alignment(
                    previous_progress={component: 0.0 for component in components},
                    current_progress={component: 0.0 for component in components},
                    source_budgets=source_budgets,
                    target_budgets=target_budgets,
                )
            else:
                alignment = flow_alignment(
                    previous_progress={
                        component: 0.0 for component in self._momentum_delta
                    },
                    current_progress=self._momentum_delta,
                    source_budgets=source_budgets,
                    target_budgets=target_budgets,
                )
        else:
            alignment = flow_alignment(
                previous_progress=self._reference_progress,
                current_progress=current,
                source_budgets=source_budgets,
                target_budgets=target_budgets,
            )
        opposed = alignment["verdict"] == "OPPOSES_OBSERVED_SEMANTIC_FLOW"
        direction_absent = (
            alignment["verdict"] == "NO_DIRECTIONAL_SEMANTIC_EVIDENCE"
        )
        directional_mass_insufficient = (
            self._momentum_transition_mass
            < self.minimum_directional_transition_mass
        )
        suppress = bool(
            incumbent_service_safe
            and (
                opposed
                or (
                    self.require_directional_evidence
                    and (direction_absent or directional_mass_insufficient)
                )
            )
        )
        if not incumbent_service_safe:
            reason = "SERVICE_SAFETY_OVERRIDE"
        elif opposed:
            reason = "SEMANTIC_FLOW_OPPOSITION"
        elif self.require_directional_evidence and (
            direction_absent or directional_mass_insufficient
        ):
            reason = "DIRECTIONAL_SEMANTIC_EVIDENCE_REQUIRED"
        elif alignment["verdict"] == "NO_DIRECTIONAL_SEMANTIC_EVIDENCE":
            reason = "NO_DIRECTIONAL_SEMANTIC_EVIDENCE"
        else:
            reason = "SEMANTIC_FLOW_ALIGNED"
        return SemanticFlowGuardDecision(
            alignment_score=float(alignment["alignment_score"]),
            verdict=str(alignment["verdict"]),
            suppress_action=suppress,
            reason=reason,
            normalized_progress=current,
            reference_progress=reference_progress,
            semantic_progress_delta=alignment["semantic_progress_delta"],
            budget_delta_fraction=alignment["budget_delta_fraction"],
            incumbent_service_safe=incumbent_service_safe,
            reference_policy=self.reference_policy,
            directional_evidence_required=self.require_directional_evidence,
            directional_transition_mass=self._momentum_transition_mass,
            minimum_directional_transition_mass=(
                self.minimum_directional_transition_mass
            ),
        )

    def mark_action_committed(self, *, frontier: Mapping[str, Any]) -> None:
        current = normalized_progress(frontier)
        self._reference_progress = current
        if self.reference_policy == LATEST_NONZERO_SEMANTIC_TRANSITION:
            self._last_observed_progress = current
            self._last_observed_mass = {
                str(component): float(value)
                for component, value in (frontier.get("progress_mass") or {}).items()
            }
            self._momentum_delta = None
            self._momentum_transition_mass = 0.0
