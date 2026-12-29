"""Compile set-valued next frontiers from materialized AME continuations.

The current request of a live child has two correlated next-stage outcomes:
the continuation can remain on its source component, or it can take its exact
return edge to the suspended target.  They are alternatives for the same
roots, not two additive queues.  This module preserves that distinction and
conserves root mass in every alternative.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Tuple

from orchestration.semantic.frontier import RuntimeFrontierCompilation


class ContinuationAlternativeFrontierError(ValueError):
    pass


@dataclass(frozen=True)
class ContinuationAlternative:
    alternative_id: str
    work_by_component: Tuple[Tuple[str, float], ...]
    root_mass: float
    # Component-private materialized footprint used to lower a post-stage
    # capacity quote.  It is deliberately absent from ``to_mapping`` and from
    # the global recourse allocator interface.
    private_materialized_extent_by_component: Tuple[Tuple[str, int], ...] = ()
    private_extent_unit: str = "TOKENS"

    def __post_init__(self) -> None:
        if not self.alternative_id:
            raise ContinuationAlternativeFrontierError("alternative id is empty")
        values = dict(self.work_by_component)
        if len(values) != len(self.work_by_component) or any(
            not component or not math.isfinite(float(value)) or float(value) <= 0.0
            for component, value in self.work_by_component
        ):
            raise ContinuationAlternativeFrontierError(
                "alternative component work is malformed"
            )
        if not math.isfinite(float(self.root_mass)) or self.root_mass <= 0.0:
            raise ContinuationAlternativeFrontierError(
                "alternative root mass must be positive"
            )
        if not math.isclose(
            sum(float(value) for value in values.values()),
            float(self.root_mass),
            rel_tol=1e-9,
            abs_tol=1e-9,
        ):
            raise ContinuationAlternativeFrontierError(
                "each alternative must conserve exact-return root mass"
            )
        extents = dict(self.private_materialized_extent_by_component)
        if len(extents) != len(self.private_materialized_extent_by_component) or any(
            not component
            or not isinstance(value, int)
            or isinstance(value, bool)
            or value < 0
            for component, value in self.private_materialized_extent_by_component
        ):
            raise ContinuationAlternativeFrontierError(
                "private materialized extent is malformed"
            )
        if self.private_extent_unit != "TOKENS":
            raise ContinuationAlternativeFrontierError(
                "runtime LLM frontier requires token extents"
            )

    def work_for(self, component_instance_id: str) -> float:
        return float(dict(self.work_by_component).get(component_instance_id, 0.0))

    def private_materialized_extent_for(self, component_instance_id: str) -> int:
        return int(
            dict(self.private_materialized_extent_by_component).get(
                component_instance_id, 0
            )
        )

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.continuation-alternative.v1",
            "alternative_id": self.alternative_id,
            "work_by_component": dict(self.work_by_component),
            "root_mass": float(self.root_mass),
            "progress_conservation_unit": "ROOT",
            "private_materialized_extent_exposed": False,
        }


def compile_exact_return_alternatives(
    frontier: RuntimeFrontierCompilation,
) -> Tuple[ContinuationAlternative, ...]:
    """Return STAY/RETURN alternatives without a branch probability.

    An empty exact-return frontier produces no PL terminal factor, which lets
    the caller degenerate exactly to its OS objective.
    """

    mass = float(frontier.exact_return_root_mass)
    source = tuple(frontier.exact_return_source_mass)
    target = tuple(frontier.exact_return_successor_mass)
    if mass == 0.0:
        if source or target:
            raise ContinuationAlternativeFrontierError(
                "zero exact-return mass has nonempty alternatives"
            )
        return ()
    return (
        ContinuationAlternative(
            alternative_id="STAY_ON_CURRENT_COMPONENT",
            work_by_component=source,
            root_mass=mass,
            private_materialized_extent_by_component=(
                frontier.exact_return_source_materialized_token_demand
            ),
        ),
        ContinuationAlternative(
            alternative_id="TAKE_EXACT_RETURN_EDGE",
            work_by_component=target,
            root_mass=mass,
            private_materialized_extent_by_component=(
                frontier.exact_return_retained_token_demand
            ),
        ),
    )
