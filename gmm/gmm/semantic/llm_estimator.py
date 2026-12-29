"""Adapter from canonical KVCached projections to M1 component terminals.

This module contains no KVCached import and no actuation method.  It validates
an immutable projection record against the M1 request, then combines it with a
separately supplied response-catalog cell.  Feasibility evidence and response
values therefore retain distinct authorities.
"""

from __future__ import annotations

from typing import Mapping, Sequence

from .allocator import EstimateFeasibility
from .estimator import (
    CMMEstimator,
    ComponentEstimateRequest,
    ComponentEstimateTerminal,
    ComponentResponseSample,
    EstimatorError,
)


class LLMProjectionEstimator(CMMEstimator):
    """Strict, side-effect-free interpreter for frozen LLM projections."""

    def __init__(
        self,
        *,
        projections_by_vector: Mapping[str, Mapping[str, object]],
        response_samples_by_vector: Mapping[
            str, Sequence[ComponentResponseSample]
        ],
    ) -> None:
        self._projections = dict(projections_by_vector)
        self._samples = {
            key: tuple(value) for key, value in response_samples_by_vector.items()
        }

    @staticmethod
    def _identity_error(
        request: ComponentEstimateRequest, projection: Mapping[str, object]
    ) -> str | None:
        checks = (
            ("component_instance_id", request.component_instance_id),
            ("candidate_vector_digest", request.candidate_vector_digest),
            ("state_stamp_digest", request.state_stamp_digest),
            ("catalog_binding_digest", request.catalog_binding_digest),
        )
        for field, expected in checks:
            if projection.get(field) != expected:
                return f"PROJECTION_{field.upper()}_MISMATCH"
        if request.component_class != "LLM":
            return "PROJECTION_COMPONENT_CLASS_NOT_LLM"
        if projection.get("projection_scope") != "SCORING_ONLY":
            return "PROJECTION_NOT_SCORING_ONLY"
        if projection.get("side_effects") is not False:
            return "PROJECTION_HAS_SIDE_EFFECTS"
        if projection.get("actuation") is not None:
            return "PROJECTION_HAS_ACTUATION"
        return None

    def estimate(
        self, request: ComponentEstimateRequest
    ) -> ComponentEstimateTerminal:
        projection = self._projections.get(request.candidate_vector_digest)
        if projection is None:
            return ComponentEstimateTerminal.from_request(
                request,
                feasibility=EstimateFeasibility.UNKNOWN,
                proof_class="UNKNOWN",
                uncertainty_kind="EPISTEMIC_RESPONSE",
                reason="LLM_PROJECTION_UNAVAILABLE",
            )
        identity_error = self._identity_error(request, projection)
        if identity_error:
            raise EstimatorError(identity_error)

        feasibility = projection.get("feasibility")
        proof_class = str(projection.get("proof_class", "UNKNOWN"))
        reason = str(projection.get("reason", ""))
        if feasibility == "INFEASIBLE":
            if proof_class != "HARD_INPUT_FLOOR":
                raise EstimatorError("unsupported LLM infeasibility proof")
            return ComponentEstimateTerminal.from_request(
                request,
                feasibility=EstimateFeasibility.INFEASIBLE,
                proof_class=proof_class,
                uncertainty_kind="NONE",
                reason=reason,
            )
        if feasibility == "UNKNOWN":
            return ComponentEstimateTerminal.from_request(
                request,
                feasibility=EstimateFeasibility.UNKNOWN,
                proof_class="UNKNOWN",
                uncertainty_kind="EPISTEMIC_RESPONSE",
                reason=reason or "LLM_PROJECTION_UNKNOWN",
            )
        if feasibility != "FEASIBLE":
            raise EstimatorError("unexpected LLM projection feasibility")

        # A local observed epoch is useful for debugging but is not a causal
        # source-state binding for performance claims.
        if projection.get("strong_budget_terminal") is not True:
            return ComponentEstimateTerminal.from_request(
                request,
                feasibility=EstimateFeasibility.UNKNOWN,
                proof_class="UNKNOWN",
                uncertainty_kind="EPISTEMIC_RESPONSE",
                reason="SOURCE_BUDGET_GENERATION_NOT_CAUSALLY_BOUND",
            )
        samples = self._samples.get(request.candidate_vector_digest, ())
        if not samples:
            return ComponentEstimateTerminal.from_request(
                request,
                feasibility=EstimateFeasibility.UNKNOWN,
                proof_class="UNKNOWN",
                uncertainty_kind="EPISTEMIC_RESPONSE",
                reason="LLM_RESPONSE_CATALOG_CELL_UNAVAILABLE",
            )
        return ComponentEstimateTerminal.from_request(
            request,
            feasibility=EstimateFeasibility.FEASIBLE,
            proof_class="BOUND_GUARANTEE_WITH_BOUND_RESPONSE_CELL",
            uncertainty_kind="NONE",
            reason=reason,
            samples=samples,
        )

