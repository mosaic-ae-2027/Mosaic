"""Reference AME semantic-backpressure scorer.

This module is deliberately experiment-only.  It defines the smallest value
overlay needed to compare Ours-OS and Ours-Full over an identical, externally
generated candidate set.  It does not generate candidates, inspect agent
suffixes, or issue budget commands.

All values use the frozen controller's objective unit over one declared
control horizon:

* ``anonymous_work_mass * opportunity_per_work`` is the Ours-OS progress value;
* AME redistributes the same total anonymous mass according to a
  root-conserving frontier distribution; and
* transition and live-state recovery debts are expressed in the same unit.

Consequently, using the anonymous OS mass as semantic progress and providing no
residency claims reproduces the OS score exactly.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable, Mapping, Tuple


class SemanticBackpressureError(ValueError):
    """Raised when a shadow-scoring input violates the frozen contract."""


def _finite(name: str, value: float, *, nonnegative: bool = False) -> float:
    result = float(value)
    if not math.isfinite(result):
        raise SemanticBackpressureError(f"{name} must be finite")
    if nonnegative and result < 0.0:
        raise SemanticBackpressureError(f"{name} must be nonnegative")
    return result


def _nonempty(name: str, value: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticBackpressureError(f"{name} must be nonempty")
    return value


@dataclass(frozen=True)
class ComponentOpportunity:
    """One candidate's physical opportunity for one component.

    ``opportunity_per_work`` may be negative when the candidate removes useful
    capacity.  It is supplied by the frozen OS controller from observable
    pressure and online feedback; AME does not estimate it independently.
    """

    component_id: str
    anonymous_work_mass: float
    opportunity_per_work: float

    def __post_init__(self) -> None:
        _nonempty("component_id", self.component_id)
        _finite("anonymous_work_mass", self.anonymous_work_mass, nonnegative=True)
        _finite("opportunity_per_work", self.opportunity_per_work)


@dataclass(frozen=True)
class CandidateProjection:
    """OS-owned projection of one already feasible candidate action."""

    candidate_id: str
    opportunities: Tuple[ComponentOpportunity, ...]
    transition_debt: float = 0.0
    displaced_state_group_digests: Tuple[str, ...] = ()

    def __post_init__(self) -> None:
        _nonempty("candidate_id", self.candidate_id)
        _finite("transition_debt", self.transition_debt, nonnegative=True)
        component_ids = [item.component_id for item in self.opportunities]
        if not component_ids:
            raise SemanticBackpressureError("candidate requires component opportunities")
        if len(component_ids) != len(set(component_ids)):
            raise SemanticBackpressureError(
                "candidate component opportunities must be unique"
            )
        groups = list(self.displaced_state_group_digests)
        if len(groups) != len(set(groups)):
            raise SemanticBackpressureError(
                "a candidate cannot displace one physical state group twice"
            )
        for digest in groups:
            _nonempty("displaced_state_group_digest", digest)


@dataclass(frozen=True)
class ResidencyDebt:
    """Root-weighted recovery debt for one physically deduplicated state group."""

    state_group_digest: str
    component_id: str
    recovery_debt: float

    def __post_init__(self) -> None:
        _nonempty("state_group_digest", self.state_group_digest)
        _nonempty("component_id", self.component_id)
        _finite("recovery_debt", self.recovery_debt, nonnegative=True)


@dataclass(frozen=True)
class SemanticPressure:
    """Identity-free AME pressure at one materialized semantic cut.

    ``active_root_mass`` is normally the number (or total external priority) of
    open roots.  The compiler must conserve it across distinct progress
    components, so concurrent requests or child fan-out cannot multiply a
    root's objective weight.
    """

    progress_mass: Tuple[Tuple[str, float], ...]
    active_root_mass: float
    residency: Tuple[ResidencyDebt, ...] = ()

    def __post_init__(self) -> None:
        active = _finite("active_root_mass", self.active_root_mass, nonnegative=True)
        seen_components = set()
        total = 0.0
        for component_id, raw_mass in self.progress_mass:
            _nonempty("progress component_id", component_id)
            if component_id in seen_components:
                raise SemanticBackpressureError(
                    "semantic progress component ids must be unique"
                )
            seen_components.add(component_id)
            total += _finite("progress mass", raw_mass, nonnegative=True)
        if not math.isclose(total, active, rel_tol=1e-12, abs_tol=1e-12):
            raise SemanticBackpressureError(
                "semantic progress must conserve active root mass"
            )
        groups = [claim.state_group_digest for claim in self.residency]
        if len(groups) != len(set(groups)):
            raise SemanticBackpressureError(
                "residency must be physically deduplicated by state group"
            )

    @property
    def progress_by_component(self) -> Mapping[str, float]:
        return dict(self.progress_mass)

    @classmethod
    def os_degeneration(
        cls, opportunities: Iterable[ComponentOpportunity]
    ) -> "SemanticPressure":
        progress = tuple(
            (item.component_id, float(item.anonymous_work_mass))
            for item in opportunities
        )
        return cls(
            progress_mass=progress,
            active_root_mass=sum(value for _, value in progress),
            residency=(),
        )


@dataclass(frozen=True)
class CandidateScore:
    candidate_id: str
    os_progress_value: float
    transition_debt: float
    os_score: float
    semantic_progress_value: float
    semantic_mass_scale: float
    progress_reweighting: float
    residency_debt: float
    full_score: float


def score_candidate(
    candidate: CandidateProjection,
    semantics: SemanticPressure,
) -> CandidateScore:
    """Score one candidate without changing feasibility or causing side effects."""

    progress = semantics.progress_by_component
    opportunity_components = {item.component_id for item in candidate.opportunities}
    unknown = set(progress) - opportunity_components
    if unknown:
        raise SemanticBackpressureError(
            "semantic progress has no OS opportunity for components: "
            + ", ".join(sorted(unknown))
        )

    os_progress = sum(
        item.anonymous_work_mass * item.opportunity_per_work
        for item in candidate.opportunities
    )
    anonymous_mass = sum(
        item.anonymous_work_mass for item in candidate.opportunities
    )
    if semantics.active_root_mass > 0.0:
        # Root weights determine only where the fixed amount of controller
        # work mass is placed.  They must not silently rescale movement costs
        # merely because one runtime exposes more continuations per root.
        semantic_mass_scale = anonymous_mass / semantics.active_root_mass
    elif anonymous_mass == 0.0:
        semantic_mass_scale = 0.0
    else:
        raise SemanticBackpressureError(
            "nonempty anonymous work requires a nonempty semantic frontier"
        )
    semantic_progress = sum(
        semantic_mass_scale
        * progress.get(item.component_id, 0.0)
        * item.opportunity_per_work
        for item in candidate.opportunities
    )
    debt_by_group = {
        claim.state_group_digest: claim.recovery_debt
        for claim in semantics.residency
    }
    residency_debt = sum(
        debt_by_group.get(group, 0.0)
        for group in candidate.displaced_state_group_digests
    )
    os_score = os_progress - candidate.transition_debt
    full_score = semantic_progress - candidate.transition_debt - residency_debt
    return CandidateScore(
        candidate_id=candidate.candidate_id,
        os_progress_value=os_progress,
        transition_debt=candidate.transition_debt,
        os_score=os_score,
        semantic_progress_value=semantic_progress,
        semantic_mass_scale=semantic_mass_scale,
        progress_reweighting=semantic_progress - os_progress,
        residency_debt=residency_debt,
        full_score=full_score,
    )


def rank_candidates(
    candidates: Iterable[CandidateProjection],
    semantics: SemanticPressure,
) -> Tuple[CandidateScore, ...]:
    """Return a deterministic best-first shadow ranking (higher is better)."""

    scores = [score_candidate(candidate, semantics) for candidate in candidates]
    return tuple(sorted(scores, key=lambda item: (-item.full_score, item.candidate_id)))
