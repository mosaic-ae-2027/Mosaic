"""Root-conserving MAY_CALL frontiers and their maximin readiness surface.

This is the PL term used before a dynamic call branch is resolved.  It does
not predict a branch probability or a request size.  Each possible frontier
contains the same root mass.  Candidate budgets are normalized over the
frozen byte lattice, and the allocator preserves the worst prepared semantic
alternative lexicographically rather than fitting an OS/PL exchange weight.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

from orchestration.semantic.continuation_frontier import (
    ContinuationAlternative,
)
from orchestration.semantic.frontier import RuntimeFrontierCompilation
from ams.effects import ComponentMayCallEffect


class SemanticOptionSurfaceError(ValueError):
    pass


def compile_may_call_alternatives(
    frontier: RuntimeFrontierCompilation,
    effects: Sequence[ComponentMayCallEffect],
    *,
    component_domain: Sequence[str],
) -> Tuple[ContinuationAlternative, ...]:
    """Compile STAY/MAY_CALL alternatives without multiplying root mass."""

    domain = {str(item) for item in component_domain}
    if not domain or "" in domain:
        raise SemanticOptionSurfaceError("component domain is malformed")
    current = dict(frontier.pressure.progress_mass)
    if not current or not set(current).issubset(domain):
        return ()
    mass = float(frontier.pressure.active_root_mass)
    if not math.isclose(sum(current.values()), mass, rel_tol=1e-9, abs_tol=1e-9):
        raise SemanticOptionSurfaceError("current frontier does not conserve roots")
    alternatives = [
        ContinuationAlternative(
            alternative_id="STAY_ON_CURRENT_COMPONENT",
            work_by_component=tuple(sorted(current.items())),
            root_mass=mass,
        )
    ]
    seen = {tuple(sorted(current.items()))}
    for effect in effects:
        source = effect.source_component_id
        if source not in domain or not set(effect.target_component_ids).issubset(domain):
            raise SemanticOptionSurfaceError(
                "program effect is outside the deployed component domain"
            )
        source_mass = float(current.get(source, 0.0))
        if source_mass <= 0.0:
            continue
        for target in effect.target_component_ids:
            shifted = dict(current)
            shifted.pop(source, None)
            shifted[target] = shifted.get(target, 0.0) + source_mass
            work = tuple(sorted((key, value) for key, value in shifted.items() if value))
            if work in seen:
                continue
            seen.add(work)
            alternatives.append(
                ContinuationAlternative(
                    alternative_id=f"MAY_CALL:{source}->{target}",
                    work_by_component=work,
                    root_mass=mass,
                )
            )
    # STAY alone carries no unresolved cross-component choice and must reduce
    # bit-for-bit to the OS allocation.
    return tuple(alternatives) if len(alternatives) > 1 else ()


@dataclass(frozen=True)
class SemanticOptionSurface:
    current_candidate_id: str
    preferred_candidate_id: str
    scores: Tuple[Mapping[str, Any], ...]
    alternative_count: int
    root_mass: float
    materialized_target_mass: float

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.semantic-option-surface.v1",
            "objective": "MAXIMIZE_MIN_NORMALIZED_BYTE_READINESS",
            "current_candidate_id": self.current_candidate_id,
            "preferred_candidate_id": self.preferred_candidate_id,
            "alternative_count": self.alternative_count,
            "root_mass": self.root_mass,
            "materialized_target_mass": self.materialized_target_mass,
            # A declared MAY_CALL alternative does not allocate bytes to an
            # unmaterialized target.  It only keeps the allocator away from a
            # zero-elasticity boundary from which that legal continuation
            # could not be served without an additional resize.  This is an
            # option-feasibility constraint, not a preload command.
            "viability_active": True,
            "viability_activation": "DECLARED_MAY_CALL_OPTION_ELASTICITY",
            "unmaterialized_target_preloaded": False,
            "scores": list(self.scores),
            "normalization": "PER_COMPONENT_FROZEN_BYTE_LATTICE",
            "branch_probabilities_used": False,
            "alternatives_additive": False,
            "component_type_used": False,
            "native_component_state_used": False,
            "page_count_used": False,
        }


def build_semantic_option_surface(
    alternatives: Sequence[ContinuationAlternative],
    *,
    candidate_budget_bytes: Mapping[str, Mapping[str, int]],
    admitted_candidate_ids: Sequence[str],
    current_candidate_id: str,
    candidate_reserve_bytes: Mapping[str, int] | None = None,
) -> SemanticOptionSurface | None:
    """Return a maximin readiness order over a fixed total-byte lattice."""

    alternatives = tuple(alternatives)
    if not alternatives:
        return None
    candidates = {
        str(candidate): {str(k): int(v) for k, v in budgets.items()}
        for candidate, budgets in candidate_budget_bytes.items()
    }
    admitted = {str(item) for item in admitted_candidate_ids}
    if current_candidate_id not in admitted or not admitted.issubset(candidates):
        raise SemanticOptionSurfaceError("admitted candidate domain is invalid")
    component_domains = {tuple(sorted(value)) for value in candidates.values()}
    if len(component_domains) != 1:
        raise SemanticOptionSurfaceError("candidate component domains differ")
    components = tuple(next(iter(component_domains)))
    reserves = {
        candidate: int((candidate_reserve_bytes or {}).get(candidate, 0))
        for candidate in candidates
    }
    if set(reserves) != set(candidates) or any(value < 0 for value in reserves.values()):
        raise SemanticOptionSurfaceError("candidate reserve domain is invalid")
    totals = {
        sum(value.values()) + reserves[candidate]
        for candidate, value in candidates.items()
    }
    if len(totals) != 1:
        raise SemanticOptionSurfaceError(
            "semantic option candidates plus reserve must conserve identical total bytes"
        )
    bounds = {
        component: (
            min(value[component] for value in candidates.values()),
            max(value[component] for value in candidates.values()),
        )
        for component in components
    }
    if any(high <= low for low, high in bounds.values()):
        raise SemanticOptionSurfaceError(
            "every component needs a nondegenerate frozen byte range"
        )
    root_masses = {float(item.root_mass) for item in alternatives}
    if len(root_masses) != 1:
        raise SemanticOptionSurfaceError("semantic alternatives do not conserve roots")
    root_mass = next(iter(root_masses))
    stay_work = {
        component: alternatives[0].work_for(component) for component in components
    }
    may_call_targets = {
        component
        for alternative in alternatives[1:]
        for component in components
        if alternative.work_for(component) > stay_work[component]
        and not math.isclose(
            alternative.work_for(component),
            stay_work[component],
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    }
    materialized_target_mass = sum(stay_work[item] for item in may_call_targets)
    scores = []
    for candidate in sorted(admitted):
        readiness = {
            component: (
                (candidates[candidate][component] - bounds[component][0])
                / (bounds[component][1] - bounds[component][0])
            )
            for component in components
        }
        alternative_scores = []
        for alternative in alternatives:
            score = sum(
                alternative.work_for(component) / root_mass * readiness[component]
                for component in components
            )
            alternative_scores.append(
                {
                    "alternative_id": alternative.alternative_id,
                    "normalized_byte_readiness": score,
                }
            )
        minimum = min(item["normalized_byte_readiness"] for item in alternative_scores)
        scores.append(
            {
                "candidate_id": candidate,
                "semantic_option_min_readiness": minimum,
                "alternative_readiness": alternative_scores,
            }
        )
    best_value = max(item["semantic_option_min_readiness"] for item in scores)
    best = [
        item
        for item in scores
        if math.isclose(
            item["semantic_option_min_readiness"],
            best_value,
            rel_tol=1e-12,
            abs_tol=1e-12,
        )
    ]
    preferred = min(
        best,
        key=lambda item: (
            0 if item["candidate_id"] == current_candidate_id else 1,
            item["candidate_id"],
        ),
    )
    return SemanticOptionSurface(
        current_candidate_id=current_candidate_id,
        preferred_candidate_id=str(preferred["candidate_id"]),
        scores=tuple(scores),
        alternative_count=len(alternatives),
        root_mass=root_mass,
        materialized_target_mass=materialized_target_mass,
    )
