"""First-event treatment for one component-opaque semantic budget veto."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping

from gmm.online.policy import (
    RecedingExpectedCostDecision,
)


class FirstSemanticVetoTreatmentError(ValueError):
    pass


def _finite(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise FirstSemanticVetoTreatmentError(f"{name} must be numeric") from exc
    if not math.isfinite(result):
        raise FirstSemanticVetoTreatmentError(f"{name} must be finite")
    return result


def _score(allocation: Mapping[str, Any], candidate: str) -> Mapping[str, Any]:
    for item in allocation.get("scores") or ():
        if isinstance(item, Mapping) and item.get("candidate_id") == candidate:
            return item
    raise FirstSemanticVetoTreatmentError(
        f"candidate score is unavailable: {candidate}"
    )


def _public_marginal_recovery(
    expected_cost_shadow: Mapping[str, Any],
    *,
    incumbent: str,
    target: str,
) -> tuple[float, Mapping[str, Any]]:
    arms = expected_cost_shadow.get("component_quotes") or {}
    full = arms.get("OURS_FULL")
    if not isinstance(full, Mapping):
        raise FirstSemanticVetoTreatmentError("Full public quotes are unavailable")
    incumbent_quotes = full.get(incumbent)
    target_quotes = full.get(target)
    if not isinstance(incumbent_quotes, Mapping) or not isinstance(
        target_quotes, Mapping
    ):
        raise FirstSemanticVetoTreatmentError(
            "incumbent or target Full quote is unavailable"
        )
    if set(incumbent_quotes) != set(target_quotes) or not target_quotes:
        raise FirstSemanticVetoTreatmentError("component quote domains differ")
    components = {}
    total = 0.0
    for component in sorted(target_quotes):
        source = incumbent_quotes[component]
        destination = target_quotes[component]
        if not isinstance(source, Mapping) or not isinstance(destination, Mapping):
            raise FirstSemanticVetoTreatmentError("component quote must be an object")
        if (
            source.get("native_component_state_exposed") is not False
            or destination.get("native_component_state_exposed") is not False
        ):
            raise FirstSemanticVetoTreatmentError(
                "native component state cannot enter the event treatment"
            )
        delta = _finite(
            "target recovery mean", destination.get("recovery_mean_seconds")
        ) - _finite("incumbent recovery mean", source.get("recovery_mean_seconds"))
        total += delta
        components[str(component)] = {
            "source_budget_bytes": int(destination["source_budget_bytes"]),
            "target_budget_bytes": int(destination["target_budget_bytes"]),
            "marginal_recovery_mean_seconds": delta,
            "comparison_uncertainty_seconds": _finite(
                "comparison uncertainty",
                destination.get("comparison_uncertainty_seconds"),
            ),
            "semantic_epoch": destination.get("semantic_epoch"),
            "physical_epoch": destination.get("physical_epoch"),
        }
    return total, components


def semantic_veto_certificate(
    expected_cost_shadow: Mapping[str, Any],
    *,
    os_decision: RecedingExpectedCostDecision,
) -> Mapping[str, Any] | None:
    """Return a certificate only for an authorized OS move vetoed by Full."""

    target = os_decision.action_candidate_id
    if target is None:
        return None
    incumbent = os_decision.incumbent_candidate_id
    ours_os = expected_cost_shadow.get("ours_os")
    ours_full = expected_cost_shadow.get("ours_full")
    if not isinstance(ours_os, Mapping) or not isinstance(ours_full, Mapping):
        raise FirstSemanticVetoTreatmentError("dual-arm allocation is unavailable")
    if (
        ours_os.get("current_candidate_id") != incumbent
        or ours_full.get("current_candidate_id") != incumbent
    ):
        raise FirstSemanticVetoTreatmentError("dual-arm incumbents differ")
    if ours_full.get("preferred_candidate_id") != incumbent:
        return None
    marginal_recovery, components = _public_marginal_recovery(
        expected_cost_shadow, incumbent=incumbent, target=target
    )
    if marginal_recovery <= 0.0:
        return None
    os_incumbent = _score(ours_os, incumbent)
    os_target = _score(ours_os, target)
    full_incumbent = _score(ours_full, incumbent)
    full_target = _score(ours_full, target)
    return {
        "schema_version": "ame.first-semantic-veto-certificate.v1",
        "tick": os_decision.tick,
        "incumbent_candidate_id": incumbent,
        "os_target_candidate_id": target,
        "os_global_preferred_candidate_id": (
            os_decision.global_preferred_candidate_id
        ),
        "os_expected_improvement_seconds": (
            os_decision.expected_improvement_seconds
        ),
        "full_prefers_incumbent": True,
        "full_target_minus_incumbent_expected_seconds": (
            _finite("Full target expected cost", full_target["expected_total_seconds"])
            - _finite(
                "Full incumbent expected cost",
                full_incumbent["expected_total_seconds"],
            )
        ),
        "os_target_minus_incumbent_expected_seconds": (
            _finite("OS target expected cost", os_target["expected_total_seconds"])
            - _finite(
                "OS incumbent expected cost",
                os_incumbent["expected_total_seconds"],
            )
        ),
        "marginal_recovery_mean_seconds": marginal_recovery,
        "components": components,
        "policy_input": "PUBLIC_OPAQUE_EXPECTED_COST_QUOTES_ONLY",
        "native_component_state_exposed": False,
    }


@dataclass(frozen=True)
class FirstSemanticVetoDecision:
    status: str
    suppress_os_action: bool
    certificate: Mapping[str, Any] | None

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "status": self.status,
            "suppress_os_action": self.suppress_os_action,
            "certificate": self.certificate,
        }


class FirstSemanticVetoTreatment:
    """Apply TAKE or HOLD at only the first contiguous semantic-veto episode."""

    def __init__(self, *, treatment: str) -> None:
        if treatment not in {"TAKE", "HOLD"}:
            raise FirstSemanticVetoTreatmentError("treatment must be TAKE or HOLD")
        self.treatment = treatment
        self.triggered = False
        self.episode_active = False
        self.episode_completed = False
        self.trigger_certificate: Mapping[str, Any] | None = None
        self.finished_reason: str | None = None

    def observe(
        self,
        expected_cost_shadow: Mapping[str, Any],
        *,
        os_decision: RecedingExpectedCostDecision,
    ) -> FirstSemanticVetoDecision:
        if self.episode_completed:
            return FirstSemanticVetoDecision(
                status="POST_EVENT_COMMON_OS",
                suppress_os_action=False,
                certificate=None,
            )
        certificate = semantic_veto_certificate(
            expected_cost_shadow, os_decision=os_decision
        )
        if not self.triggered:
            if certificate is None:
                return FirstSemanticVetoDecision(
                    status="WAITING_FOR_FIRST_SEMANTIC_VETO",
                    suppress_os_action=False,
                    certificate=None,
                )
            self.triggered = True
            self.trigger_certificate = certificate
            if self.treatment == "TAKE":
                self.episode_completed = True
                self.finished_reason = "OS_MOVE_TAKEN_AT_TRIGGER"
                return FirstSemanticVetoDecision(
                    status="FIRST_SEMANTIC_VETO_TAKE",
                    suppress_os_action=False,
                    certificate=certificate,
                )
            self.episode_active = True
            return FirstSemanticVetoDecision(
                status="FIRST_SEMANTIC_VETO_HOLD",
                suppress_os_action=True,
                certificate=certificate,
            )
        if self.episode_active and certificate is not None:
            return FirstSemanticVetoDecision(
                status="SEMANTIC_VETO_EPISODE_HOLD",
                suppress_os_action=True,
                certificate=certificate,
            )
        self.episode_active = False
        self.episode_completed = True
        self.finished_reason = "PUBLIC_SEMANTIC_VETO_ENDED"
        return FirstSemanticVetoDecision(
            status="SEMANTIC_VETO_EPISODE_RELEASED",
            suppress_os_action=False,
            certificate=None,
        )

    def mark_workload_terminal(self) -> None:
        if self.episode_active:
            self.episode_active = False
            self.episode_completed = True
            self.finished_reason = "WORKLOAD_COMPLETED_DURING_HOLD"

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.first-semantic-veto-treatment.v1",
            "treatment": self.treatment,
            "triggered": self.triggered,
            "episode_active": self.episode_active,
            "episode_completed": self.episode_completed,
            "finished_reason": self.finished_reason,
            "trigger_certificate": self.trigger_certificate,
            "event_definition": (
                "PERSISTENT_OS_MOVE_AND_FULL_INCUMBENT_WITH_POSITIVE_"
                "PUBLIC_MARGINAL_RECOVERY"
            ),
            "post_event_policy": "OURS_OS",
            "native_component_state_visible": False,
        }
