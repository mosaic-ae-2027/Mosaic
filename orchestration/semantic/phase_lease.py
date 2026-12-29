"""Component-neutral semantic phase lease for AME budget actions."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping


class SemanticPhaseLeaseError(ValueError):
    pass


def _finite_mass_map(name: str, value: Any) -> dict[str, float]:
    if not isinstance(value, Mapping):
        raise SemanticPhaseLeaseError(f"{name} must be an object")
    result = {}
    for key, raw in sorted(value.items()):
        if not isinstance(key, str) or not key:
            raise SemanticPhaseLeaseError(f"{name} has an invalid key")
        number = float(raw)
        if number < 0.0:
            raise SemanticPhaseLeaseError(f"{name} must be nonnegative")
        result[key] = number
    return result


def semantic_phase_projection(frontier: Mapping[str, Any]) -> Mapping[str, Any]:
    """Return the closed PL-only identity of one root-flow phase."""

    fields = (
        "active_root_count",
        "active_continuation_count",
        "suspended_root_count",
        "suspended_continuation_count",
        "exact_return_root_count",
    )
    counts = {}
    for field in fields:
        raw = frontier.get(field)
        if not isinstance(raw, int) or isinstance(raw, bool) or raw < 0:
            raise SemanticPhaseLeaseError(
                f"frontier {field} must be a nonnegative integer"
            )
        counts[field] = raw
    return {
        "schema_version": "ame.semantic-phase-projection.v1",
        **counts,
        "progress_mass": _finite_mass_map(
            "progress_mass", frontier.get("progress_mass")
        ),
        "residency_mass": _finite_mass_map(
            "residency_mass", frontier.get("residency_mass")
        ),
    }


def semantic_phase_digest(frontier: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        semantic_phase_projection(frontier),
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


@dataclass(frozen=True)
class SemanticPhaseLeaseDecision:
    phase_digest: str
    phase_episode: int
    phase_changed: bool
    action_already_committed_in_phase: bool
    action_candidate_present: bool
    incumbent_service_safe: bool
    suppress_action: bool
    reason: str

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.semantic-phase-lease-decision.v1",
            "phase_digest": self.phase_digest,
            "phase_episode": self.phase_episode,
            "phase_changed": self.phase_changed,
            "action_already_committed_in_phase": (
                self.action_already_committed_in_phase
            ),
            "action_candidate_present": self.action_candidate_present,
            "incumbent_service_safe": self.incumbent_service_safe,
            "suppress_action": self.suppress_action,
            "reason": self.reason,
            "future_trace_suffix_used": False,
            "component_native_state_used": False,
        }


class SemanticPhaseLease:
    """Permit at most one committed action per unchanged semantic phase."""

    def __init__(self) -> None:
        self._phase_digest: str | None = None
        self._phase_episode = -1
        self._committed = False

    def observe(
        self,
        *,
        frontier: Mapping[str, Any],
        action_candidate_present: bool,
        incumbent_service_safe: bool,
    ) -> SemanticPhaseLeaseDecision:
        digest = semantic_phase_digest(frontier)
        changed = digest != self._phase_digest
        if changed:
            self._phase_digest = digest
            self._phase_episode += 1
            self._committed = False
        suppress = bool(
            action_candidate_present and self._committed and incumbent_service_safe
        )
        if not action_candidate_present:
            reason = "NO_ACTION_CANDIDATE"
        elif not incumbent_service_safe:
            reason = "SERVICE_SAFETY_OVERRIDE"
        elif self._committed:
            reason = "UNCHANGED_SEMANTIC_PHASE_LEASE"
        else:
            reason = "FIRST_ACTION_IN_SEMANTIC_PHASE"
        return SemanticPhaseLeaseDecision(
            phase_digest=digest,
            phase_episode=self._phase_episode,
            phase_changed=changed,
            action_already_committed_in_phase=self._committed,
            action_candidate_present=action_candidate_present,
            incumbent_service_safe=incumbent_service_safe,
            suppress_action=suppress,
            reason=reason,
        )

    def mark_action_committed(self, *, phase_digest: str) -> None:
        if phase_digest != self._phase_digest:
            raise SemanticPhaseLeaseError(
                "cannot commit a lease action for a stale semantic phase"
            )
        self._committed = True
