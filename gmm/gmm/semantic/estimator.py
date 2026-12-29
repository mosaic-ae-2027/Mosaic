"""Versioned, side-effect-free CMM response boundary for AME M1.

Component estimators own physical feasibility and member response samples.
They do not know how roots compose.  A separate vector-transition estimate
owns release/grow ordering and root-visible movement delay.  The joiner binds
both relations into the complete candidate envelope consumed by the exact
shadow allocator.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Optional, Protocol, Sequence, Tuple

from .allocator import (
    CandidateResponseEnvelope,
    CandidateVector,
    EstimateFeasibility,
    MatchedResponseSample,
    TransitionCoverage,
)
from .compiler import CompiledCut, FactorMember
from .types import SemanticError, canonical_digest


class EstimatorError(SemanticError):
    """Raised when an estimate violates the M1 identity or response contract."""


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise EstimatorError("%s must be a nonempty string" % name)


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise EstimatorError("estimator payload must be finite canonical JSON") from exc


@dataclass(frozen=True)
class ComponentEstimateRequest:
    """One component projection of a compiled candidate evaluation."""

    estimate_id: str
    compiled_cut_digest: str
    candidate_vector_digest: str
    component_instance_id: str
    component_class: str
    state_stamp_digest: str
    catalog_binding_digest: str
    candidate_budget_json: str
    members: Tuple[FactorMember, ...]
    request_digest: str

    @classmethod
    def create(
        cls,
        *,
        estimate_id: str,
        compiled_cut: CompiledCut,
        vector: CandidateVector,
        component_instance_id: str,
        component_class: str,
        state_stamp_digest: str,
        catalog_binding_digest: str,
        members: Sequence[FactorMember],
    ) -> "ComponentEstimateRequest":
        for name, value in (
            ("estimate_id", estimate_id),
            ("component_instance_id", component_instance_id),
            ("component_class", component_class),
            ("state_stamp_digest", state_stamp_digest),
            ("catalog_binding_digest", catalog_binding_digest),
        ):
            _require_text(name, value)
        allocations = vector.allocations
        if component_instance_id not in allocations:
            raise EstimatorError("component is absent from candidate vector")
        projected = tuple(members)
        if not projected:
            raise EstimatorError("component estimate request requires factor members")
        for member in projected:
            if member not in compiled_cut.members:
                raise EstimatorError("estimate member is absent from compiled cut")
            if member.component_class != component_class:
                raise EstimatorError("estimate member component class mismatch")
            if not member.response_value_admissible:
                raise EstimatorError("factor has no response-estimation authority")
        member_ids = [member.factor_id for member in projected]
        if len(member_ids) != len(set(member_ids)):
            raise EstimatorError("duplicate factor member in estimate request")
        budget_json = _canonical_json(allocations[component_instance_id])
        body = {
            "schema_version": "ame.component-estimate-request.v1",
            "mode": "ESTIMATE_ONLY",
            "estimate_id": estimate_id,
            "compiled_cut_digest": compiled_cut.digest,
            "candidate_vector_digest": vector.digest,
            "component_instance_id": component_instance_id,
            "component_class": component_class,
            "state_stamp_digest": state_stamp_digest,
            "catalog_binding_digest": catalog_binding_digest,
            "candidate_budget": json.loads(budget_json),
            "members": [member.to_mapping() for member in projected],
        }
        return cls(
            estimate_id=estimate_id,
            compiled_cut_digest=compiled_cut.digest,
            candidate_vector_digest=vector.digest,
            component_instance_id=component_instance_id,
            component_class=component_class,
            state_stamp_digest=state_stamp_digest,
            catalog_binding_digest=catalog_binding_digest,
            candidate_budget_json=budget_json,
            members=projected,
            request_digest=canonical_digest(body),
        )

    @property
    def candidate_budget(self) -> Mapping[str, Any]:
        return json.loads(self.candidate_budget_json)

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.component-estimate-request.v1",
            "mode": "ESTIMATE_ONLY",
            "estimate_id": self.estimate_id,
            "compiled_cut_digest": self.compiled_cut_digest,
            "candidate_vector_digest": self.candidate_vector_digest,
            "component_instance_id": self.component_instance_id,
            "component_class": self.component_class,
            "state_stamp_digest": self.state_stamp_digest,
            "catalog_binding_digest": self.catalog_binding_digest,
            "candidate_budget": self.candidate_budget,
            "members": [member.to_mapping() for member in self.members],
            "request_digest": self.request_digest,
        }


@dataclass(frozen=True)
class ComponentResponseSample:
    scenario_id: str
    profile_block_id: str
    probability: float
    member_response_json: str

    @classmethod
    def create(
        cls,
        *,
        scenario_id: str,
        profile_block_id: str,
        probability: float,
        member_response_ms: Mapping[str, float],
    ) -> "ComponentResponseSample":
        _require_text("scenario_id", scenario_id)
        _require_text("profile_block_id", profile_block_id)
        probability = float(probability)
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            raise EstimatorError("sample probability must be finite and in [0, 1]")
        normalized = {}
        for member_id, raw in member_response_ms.items():
            _require_text("member_id", member_id)
            value = float(raw)
            if not math.isfinite(value) or value < 0.0:
                raise EstimatorError("member response must be finite and nonnegative")
            normalized[str(member_id)] = value
        return cls(
            scenario_id=scenario_id,
            profile_block_id=profile_block_id,
            probability=probability,
            member_response_json=_canonical_json(normalized),
        )

    @property
    def key(self) -> Tuple[str, str]:
        return (self.scenario_id, self.profile_block_id)

    @property
    def member_response_ms(self) -> Mapping[str, float]:
        return json.loads(self.member_response_json)


@dataclass(frozen=True)
class ComponentEstimateTerminal:
    """Side-effect-free partial response relation owned by one CMM."""

    estimate_id: str
    request_digest: str
    compiled_cut_digest: str
    candidate_vector_digest: str
    component_instance_id: str
    component_class: str
    state_stamp_digest: str
    catalog_binding_digest: str
    member_ids: Tuple[str, ...]
    feasibility: EstimateFeasibility
    proof_class: str
    uncertainty_kind: str
    reason: str = ""
    samples: Tuple[ComponentResponseSample, ...] = ()
    side_effects: bool = False

    def __post_init__(self) -> None:
        for name, value in (
            ("estimate_id", self.estimate_id),
            ("request_digest", self.request_digest),
            ("compiled_cut_digest", self.compiled_cut_digest),
            ("candidate_vector_digest", self.candidate_vector_digest),
            ("component_instance_id", self.component_instance_id),
            ("component_class", self.component_class),
            ("state_stamp_digest", self.state_stamp_digest),
            ("catalog_binding_digest", self.catalog_binding_digest),
            ("proof_class", self.proof_class),
            ("uncertainty_kind", self.uncertainty_kind),
        ):
            _require_text(name, value)
        if not self.member_ids or len(self.member_ids) != len(set(self.member_ids)):
            raise EstimatorError("component terminal requires unique member_ids")
        if self.side_effects:
            raise EstimatorError("component estimate terminal cannot carry side effects")
        if self.feasibility is EstimateFeasibility.FEASIBLE and not self.samples:
            raise EstimatorError("feasible component terminal requires response samples")
        if self.feasibility is not EstimateFeasibility.FEASIBLE and self.samples:
            raise EstimatorError("non-feasible component terminal cannot carry samples")
        support = set()
        for sample in self.samples:
            if sample.key in support:
                raise EstimatorError("duplicate component response sample key")
            support.add(sample.key)
            if set(sample.member_response_ms) != set(self.member_ids):
                raise EstimatorError("component response member coverage mismatch")
        if self.samples and abs(sum(item.probability for item in self.samples) - 1.0) > 1e-9:
            raise EstimatorError("component sample probabilities must sum to one")

    @classmethod
    def from_request(
        cls,
        request: ComponentEstimateRequest,
        *,
        feasibility: EstimateFeasibility,
        proof_class: str,
        uncertainty_kind: str,
        reason: str = "",
        samples: Sequence[ComponentResponseSample] = (),
    ) -> "ComponentEstimateTerminal":
        return cls(
            estimate_id=request.estimate_id,
            request_digest=request.request_digest,
            compiled_cut_digest=request.compiled_cut_digest,
            candidate_vector_digest=request.candidate_vector_digest,
            component_instance_id=request.component_instance_id,
            component_class=request.component_class,
            state_stamp_digest=request.state_stamp_digest,
            catalog_binding_digest=request.catalog_binding_digest,
            member_ids=tuple(member.factor_id for member in request.members),
            feasibility=feasibility,
            proof_class=proof_class,
            uncertainty_kind=uncertainty_kind,
            reason=reason,
            samples=tuple(samples),
        )


class CMMEstimator(Protocol):
    """Optional companion capability; it has no budget mutation method."""

    def estimate(
        self, request: ComponentEstimateRequest
    ) -> ComponentEstimateTerminal:
        ...


@dataclass(frozen=True)
class TransitionResponseSample:
    scenario_id: str
    profile_block_id: str
    probability: float
    root_delay_json: str
    component_ready_at_json: str

    @classmethod
    def create(
        cls,
        *,
        scenario_id: str,
        profile_block_id: str,
        probability: float,
        root_transition_delay_ms: Mapping[str, float],
        component_ready_at_ms: Mapping[str, float] | None = None,
    ) -> "TransitionResponseSample":
        _require_text("scenario_id", scenario_id)
        _require_text("profile_block_id", profile_block_id)
        probability = float(probability)
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            raise EstimatorError("transition probability must be finite and in [0, 1]")
        component_readiness = (
            {} if component_ready_at_ms is None else component_ready_at_ms
        )
        normalized = {}
        for label, values in (
            ("root transition delay", root_transition_delay_ms),
            ("component readiness", component_readiness),
        ):
            if not isinstance(values, Mapping):
                raise EstimatorError("%s must be a mapping" % label)
            for identity, raw in values.items():
                _require_text("%s identity" % label, identity)
                value = float(raw)
                if not math.isfinite(value) or value < 0.0:
                    raise EstimatorError(
                        "%s must be finite and nonnegative" % label
                    )
                normalized[str(identity)] = value
        return cls(
            scenario_id=scenario_id,
            profile_block_id=profile_block_id,
            probability=probability,
            root_delay_json=_canonical_json(
                {
                    str(key): float(value)
                    for key, value in root_transition_delay_ms.items()
                }
            ),
            component_ready_at_json=_canonical_json(
                {
                    str(key): float(value)
                    for key, value in component_readiness.items()
                }
            ),
        )

    @property
    def key(self) -> Tuple[str, str]:
        return (self.scenario_id, self.profile_block_id)

    @property
    def root_transition_delay_ms(self) -> Mapping[str, float]:
        return json.loads(self.root_delay_json)

    @property
    def component_ready_at_ms(self) -> Mapping[str, float]:
        return json.loads(self.component_ready_at_json)


@dataclass(frozen=True)
class VectorTransitionEstimate:
    """Whole-vector transition response after release/grow ordering."""

    estimate_id: str
    compiled_cut_digest: str
    candidate_vector_digest: str
    source_state_stamp_digest: str
    catalog_binding_digest: str
    transition_plan_digest: str
    feasibility: EstimateFeasibility
    coverage: TransitionCoverage
    reason: str = ""
    samples: Tuple[TransitionResponseSample, ...] = ()
    side_effects: bool = False

    def __post_init__(self) -> None:
        for name, value in (
            ("estimate_id", self.estimate_id),
            ("compiled_cut_digest", self.compiled_cut_digest),
            ("candidate_vector_digest", self.candidate_vector_digest),
            ("source_state_stamp_digest", self.source_state_stamp_digest),
            ("catalog_binding_digest", self.catalog_binding_digest),
            ("transition_plan_digest", self.transition_plan_digest),
        ):
            _require_text(name, value)
        if self.side_effects:
            raise EstimatorError("transition estimate cannot carry side effects")
        complete = (
            self.feasibility is EstimateFeasibility.FEASIBLE
            and self.coverage is TransitionCoverage.ACCOUNTED
        )
        if (
            self.feasibility is EstimateFeasibility.FEASIBLE
        ) != (self.coverage is TransitionCoverage.ACCOUNTED):
            raise EstimatorError(
                "transition is ACCOUNTED exactly when feasibility is FEASIBLE"
            )
        if complete and not self.samples:
            raise EstimatorError("accounted feasible transition requires samples")
        if not complete and self.samples:
            raise EstimatorError("unknown or infeasible transition cannot carry samples")
        support = set()
        for sample in self.samples:
            if sample.key in support:
                raise EstimatorError("duplicate transition response sample key")
            support.add(sample.key)
        if self.samples and abs(sum(item.probability for item in self.samples) - 1.0) > 1e-9:
            raise EstimatorError("transition sample probabilities must sum to one")


class CandidateEnvelopeJoiner:
    """Join component responses and one vector transition without root flattening."""

    def join(
        self,
        compiled_cut: CompiledCut,
        vector: CandidateVector,
        *,
        component_terminals: Sequence[ComponentEstimateTerminal],
        transition: VectorTransitionEstimate,
    ) -> CandidateResponseEnvelope:
        terminals = tuple(component_terminals)
        component_ids = [item.component_instance_id for item in terminals]
        if len(component_ids) != len(set(component_ids)):
            raise EstimatorError("duplicate component estimate terminal")
        for item in (*terminals, transition):
            if item.compiled_cut_digest != compiled_cut.digest:
                raise EstimatorError("estimate compiled-cut digest mismatch")
            if item.candidate_vector_digest != vector.digest:
                raise EstimatorError("estimate candidate-vector digest mismatch")

        state_bindings = {
            item.component_instance_id: item.state_stamp_digest for item in terminals
        }
        state_bindings["$transition"] = transition.source_state_stamp_digest
        catalog_bindings = {
            item.component_instance_id: item.catalog_binding_digest for item in terminals
        }
        catalog_bindings["$transition"] = transition.catalog_binding_digest
        physical_state_digest = canonical_digest(
            {"schema_version": "ame.joined-physical-state.v1", "bindings": state_bindings}
        )
        catalog_digest = canonical_digest(
            {"schema_version": "ame.joined-response-catalog.v1", "bindings": catalog_bindings}
        )
        estimate_id = "join:%s" % canonical_digest(
            {
                "compiled_cut_digest": compiled_cut.digest,
                "candidate_vector_digest": vector.digest,
                "component_estimate_ids": sorted(item.estimate_id for item in terminals),
                "transition_estimate_id": transition.estimate_id,
            }
        )

        if any(
            item.feasibility is EstimateFeasibility.INFEASIBLE
            for item in (*terminals, transition)
        ):
            return CandidateResponseEnvelope(
                estimate_id=estimate_id,
                compiled_cut_digest=compiled_cut.digest,
                vector=vector,
                physical_state_digest=physical_state_digest,
                response_catalog_digest=catalog_digest,
                feasibility=EstimateFeasibility.INFEASIBLE,
                proof_class="JOINED_INFEASIBLE",
                uncertainty_kind="NONE",
                transition_coverage=transition.coverage,
                reason="at least one component or transition is infeasible",
            )

        required = {member.factor_id: member for member in compiled_cut.members}
        owners = {}
        identity_error = None
        for terminal in terminals:
            for member_id in terminal.member_ids:
                if member_id in owners:
                    raise EstimatorError("factor response has multiple component owners")
                owners[member_id] = terminal
                member = required.get(member_id)
                if member is None:
                    raise EstimatorError("component terminal contains an unknown factor")
                if member.component_class != terminal.component_class:
                    raise EstimatorError("factor and terminal component class mismatch")
        missing = sorted(set(required) - set(owners))
        unauthorized = sorted(
            member.factor_id
            for member in compiled_cut.members
            if not member.response_value_admissible
        )
        if missing:
            identity_error = "MISSING_COMPONENT_MEMBER_RESPONSE"
        if unauthorized:
            identity_error = "FACTOR_WITHOUT_RESPONSE_AUTHORITY"
        component_unknown = any(
            item.feasibility is EstimateFeasibility.UNKNOWN for item in terminals
        )
        if identity_error or component_unknown:
            return CandidateResponseEnvelope(
                estimate_id=estimate_id,
                compiled_cut_digest=compiled_cut.digest,
                vector=vector,
                physical_state_digest=physical_state_digest,
                response_catalog_digest=catalog_digest,
                feasibility=EstimateFeasibility.UNKNOWN,
                proof_class="UNKNOWN",
                uncertainty_kind="EPISTEMIC_RESPONSE",
                transition_coverage=transition.coverage,
                transition_reason=transition.reason,
                reason=identity_error or "COMPONENT_RESPONSE_UNKNOWN",
            )

        support_error, support = self._matched_component_support(terminals)
        if support_error:
            return CandidateResponseEnvelope(
                estimate_id=estimate_id,
                compiled_cut_digest=compiled_cut.digest,
                vector=vector,
                physical_state_digest=physical_state_digest,
                response_catalog_digest=catalog_digest,
                feasibility=EstimateFeasibility.UNKNOWN,
                proof_class="UNKNOWN",
                uncertainty_kind="EPISTEMIC_RESPONSE",
                transition_coverage=transition.coverage,
                transition_reason=transition.reason,
                reason=support_error,
            )

        transition_samples = {sample.key: sample for sample in transition.samples}
        if transition.coverage is TransitionCoverage.ACCOUNTED:
            if set(transition_samples) != set(support):
                return CandidateResponseEnvelope(
                    estimate_id=estimate_id,
                    compiled_cut_digest=compiled_cut.digest,
                    vector=vector,
                    physical_state_digest=physical_state_digest,
                    response_catalog_digest=catalog_digest,
                    feasibility=EstimateFeasibility.UNKNOWN,
                    proof_class="UNKNOWN",
                    uncertainty_kind="EPISTEMIC_RESPONSE",
                    transition_coverage=TransitionCoverage.UNKNOWN,
                    transition_reason="transition sample support does not match responses",
                    reason="UNMATCHED_TRANSITION_SUPPORT",
                )
            if any(
                abs(transition_samples[key].probability - probability) > 1e-9
                for key, probability in support.items()
            ):
                return CandidateResponseEnvelope(
                    estimate_id=estimate_id,
                    compiled_cut_digest=compiled_cut.digest,
                    vector=vector,
                    physical_state_digest=physical_state_digest,
                    response_catalog_digest=catalog_digest,
                    feasibility=EstimateFeasibility.UNKNOWN,
                    proof_class="UNKNOWN",
                    uncertainty_kind="EPISTEMIC_RESPONSE",
                    transition_coverage=TransitionCoverage.UNKNOWN,
                    transition_reason="transition probabilities do not match responses",
                    reason="UNMATCHED_TRANSITION_PROBABILITY",
                )

        component_samples = [
            {sample.key: sample for sample in terminal.samples}
            for terminal in terminals
        ]
        joined_samples = []
        for key, probability in sorted(support.items()):
            member_values = {}
            for sample_map in component_samples:
                member_values.update(sample_map[key].member_response_ms)
            root_delays = (
                transition_samples[key].root_transition_delay_ms
                if transition.coverage is TransitionCoverage.ACCOUNTED
                else {}
            )
            member_ready_at = {}
            if transition.coverage is TransitionCoverage.ACCOUNTED:
                component_ready_at = transition_samples[
                    key
                ].component_ready_at_ms
                unknown_components = set(component_ready_at) - set(
                    vector.allocations
                )
                if unknown_components:
                    raise EstimatorError(
                        "transition readiness references a component absent "
                        "from the candidate vector"
                    )
                for terminal in terminals:
                    ready_at = float(
                        component_ready_at.get(
                            terminal.component_instance_id, 0.0
                        )
                    )
                    for member_id in terminal.member_ids:
                        member_ready_at[member_id] = ready_at
            joined_samples.append(
                MatchedResponseSample.create(
                    scenario_id=key[0],
                    profile_block_id=key[1],
                    probability=probability,
                    member_response_ms=member_values,
                    root_transition_delay_ms=root_delays,
                    member_ready_at_ms=member_ready_at,
                )
            )
        return CandidateResponseEnvelope(
            estimate_id=estimate_id,
            compiled_cut_digest=compiled_cut.digest,
            vector=vector,
            physical_state_digest=physical_state_digest,
            response_catalog_digest=catalog_digest,
            feasibility=EstimateFeasibility.FEASIBLE,
            proof_class="JOINED_ADMITTED_COMPONENT_TERMINALS",
            uncertainty_kind="NONE",
            transition_coverage=transition.coverage,
            transition_reason=transition.reason,
            reason=(
                "joined component and transition responses"
                if transition.coverage is TransitionCoverage.ACCOUNTED
                else "component responses joined; transition remains unknown"
            ),
            samples=tuple(joined_samples),
        )

    @staticmethod
    def _matched_component_support(
        terminals: Sequence[ComponentEstimateTerminal],
    ) -> Tuple[Optional[str], Mapping[Tuple[str, str], float]]:
        support = None
        for terminal in terminals:
            current = {sample.key: sample.probability for sample in terminal.samples}
            if support is None:
                support = current
                continue
            if set(current) != set(support):
                return "UNMATCHED_COMPONENT_SAMPLE_SUPPORT", {}
            if any(abs(current[key] - support[key]) > 1e-9 for key in support):
                return "UNMATCHED_COMPONENT_SAMPLE_PROBABILITY", {}
        return None, support or {}
