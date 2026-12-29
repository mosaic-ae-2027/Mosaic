"""Exact finite-lattice evaluator for AME compiled cuts.

The evaluator is deliberately a shadow component.  It accepts already joined,
side-effect-free response envelopes and never imports a connector, scheduler,
or budget executor.  "Exact" means exhaustive evaluation of every declared
candidate whose response envelope is admitted; it does not mean that an
empirical response catalog predicts the physical system perfectly.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from enum import Enum
from typing import Any, Mapping, Optional, Sequence, Tuple

from .compiler import CompiledCut
from .types import SemanticError, canonical_digest


class AllocatorError(SemanticError):
    """Raised when the declared finite allocation problem is malformed."""


class EstimateFeasibility(str, Enum):
    FEASIBLE = "FEASIBLE"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"


class CandidateDisposition(str, Enum):
    ADMITTED = "ADMITTED"
    INFEASIBLE = "INFEASIBLE"
    UNKNOWN = "UNKNOWN"


class TransitionCoverage(str, Enum):
    ACCOUNTED = "ACCOUNTED"
    UNKNOWN = "UNKNOWN"


class ShadowPreference(str, Enum):
    ALTERNATIVE_BEST_ADMITTED = "ALTERNATIVE_BEST_ADMITTED"
    CURRENT_BEST_ADMITTED = "CURRENT_BEST_ADMITTED"
    NO_ADMITTED_CURRENT = "NO_ADMITTED_CURRENT"


def _require_text(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise AllocatorError("%s must be a nonempty string" % name)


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
        raise AllocatorError("allocator payload must be finite canonical JSON") from exc


@dataclass(frozen=True)
class CandidateVector:
    """One point in the finite allocation lattice.

    Component-local fields remain opaque to the allocator except for the
    common budget/placement checks.  The digest excludes ``candidate_id`` so
    two labels cannot disguise the same physical vector as two candidates.
    """

    candidate_id: str
    allocations_json: str
    digest: str

    @classmethod
    def create(
        cls,
        candidate_id: str,
        allocations: Mapping[str, Mapping[str, Any]],
    ) -> "CandidateVector":
        _require_text("candidate_id", candidate_id)
        if not isinstance(allocations, Mapping) or not allocations:
            raise AllocatorError("candidate vector requires component allocations")
        normalized = {}  # type: dict[str, dict[str, Any]]
        for component_id, raw in allocations.items():
            _require_text("component_instance_id", component_id)
            if not isinstance(raw, Mapping):
                raise AllocatorError("component allocation must be a mapping")
            value = json.loads(_canonical_json(raw))
            budget = value.get("budget_bytes")
            if not isinstance(budget, int) or isinstance(budget, bool) or budget < 0:
                raise AllocatorError("budget_bytes must be a nonnegative integer")
            placement = value.get("placement")
            _require_text("placement", placement)
            normalized[str(component_id)] = value
        body = {key: normalized[key] for key in sorted(normalized)}
        allocations_json = _canonical_json(body)
        return cls(
            candidate_id=candidate_id,
            allocations_json=allocations_json,
            digest=canonical_digest(
                {"schema_version": "ame.candidate-vector.v1", "allocations": body}
            ),
        )

    @property
    def allocations(self) -> Mapping[str, Mapping[str, Any]]:
        return json.loads(self.allocations_json)

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.candidate-vector.v1",
            "candidate_id": self.candidate_id,
            "allocations": self.allocations,
            "digest": self.digest,
        }


@dataclass(frozen=True)
class MatchedResponseSample:
    """One jointly matched response block for a complete candidate vector.

    Member values are response durations measured from each effect's own
    release.  The compiler composes them through ``SEQ/ALL/ANY``.  Component
    transition terminals may additionally carry factor readiness offsets
    lowered from component readiness.  Recursive composition then exposes or
    hides transition time according to SEQ/ALL/ANY.  A legacy residual
    root-delay vector remains available for costs that cannot be expressed as
    a component readiness barrier.
    """

    scenario_id: str
    profile_block_id: str
    probability: float
    member_response_json: str
    root_transition_delay_json: str
    member_ready_at_json: str

    @classmethod
    def create(
        cls,
        *,
        scenario_id: str,
        profile_block_id: str,
        probability: float,
        member_response_ms: Mapping[str, float],
        root_transition_delay_ms: Mapping[str, float],
        member_ready_at_ms: Mapping[str, float] | None = None,
    ) -> "MatchedResponseSample":
        _require_text("scenario_id", scenario_id)
        _require_text("profile_block_id", profile_block_id)
        probability = float(probability)
        if not math.isfinite(probability) or probability < 0.0 or probability > 1.0:
            raise AllocatorError("sample probability must be finite and in [0, 1]")
        readiness = {} if member_ready_at_ms is None else member_ready_at_ms
        for label, values in (
            ("member response", member_response_ms),
            ("root transition delay", root_transition_delay_ms),
            ("member readiness", readiness),
        ):
            if not isinstance(values, Mapping):
                raise AllocatorError("%s values must be a mapping" % label)
            for key, raw in values.items():
                _require_text("%s key" % label, key)
                value = float(raw)
                if not math.isfinite(value) or value < 0.0:
                    raise AllocatorError(
                        "%s values must be finite and nonnegative" % label
                    )
        return cls(
            scenario_id=scenario_id,
            profile_block_id=profile_block_id,
            probability=probability,
            member_response_json=_canonical_json(
                {str(key): float(value) for key, value in member_response_ms.items()}
            ),
            root_transition_delay_json=_canonical_json(
                {
                    str(key): float(value)
                    for key, value in root_transition_delay_ms.items()
                }
            ),
            member_ready_at_json=_canonical_json(
                {str(key): float(value) for key, value in readiness.items()}
            ),
        )

    @property
    def key(self) -> Tuple[str, str]:
        return (self.scenario_id, self.profile_block_id)

    @property
    def member_response_ms(self) -> Mapping[str, float]:
        return json.loads(self.member_response_json)

    @property
    def root_transition_delay_ms(self) -> Mapping[str, float]:
        return json.loads(self.root_transition_delay_json)

    @property
    def member_ready_at_ms(self) -> Mapping[str, float]:
        return json.loads(self.member_ready_at_json)

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "profile_block_id": self.profile_block_id,
            "probability": self.probability,
            "member_response_ms": self.member_response_ms,
            "root_transition_delay_ms": self.root_transition_delay_ms,
            "member_ready_at_ms": self.member_ready_at_ms,
        }


@dataclass(frozen=True)
class CandidateResponseEnvelope:
    """Joined, versioned CMM response for one candidate vector."""

    estimate_id: str
    compiled_cut_digest: str
    vector: CandidateVector
    physical_state_digest: str
    response_catalog_digest: str
    feasibility: EstimateFeasibility
    proof_class: str
    uncertainty_kind: str
    transition_coverage: TransitionCoverage = TransitionCoverage.ACCOUNTED
    transition_reason: str = ""
    reason: str = ""
    samples: Tuple[MatchedResponseSample, ...] = ()
    side_effects: bool = False

    def __post_init__(self) -> None:
        for name, value in (
            ("estimate_id", self.estimate_id),
            ("compiled_cut_digest", self.compiled_cut_digest),
            ("physical_state_digest", self.physical_state_digest),
            ("response_catalog_digest", self.response_catalog_digest),
            ("proof_class", self.proof_class),
            ("uncertainty_kind", self.uncertainty_kind),
        ):
            _require_text(name, value)
        if self.side_effects:
            raise AllocatorError("shadow response envelope cannot carry side effects")
        if self.feasibility is not EstimateFeasibility.FEASIBLE and self.samples:
            raise AllocatorError("non-feasible response envelope cannot carry samples")

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.candidate-response-envelope.v1",
            "estimate_id": self.estimate_id,
            "compiled_cut_digest": self.compiled_cut_digest,
            "candidate_vector": self.vector.to_mapping(),
            "physical_state_digest": self.physical_state_digest,
            "response_catalog_digest": self.response_catalog_digest,
            "feasibility": self.feasibility.value,
            "proof_class": self.proof_class,
            "uncertainty_kind": self.uncertainty_kind,
            "transition_coverage": self.transition_coverage.value,
            "transition_reason": self.transition_reason,
            "reason": self.reason,
            "samples": [sample.to_mapping() for sample in self.samples],
            "side_effects": False,
        }


@dataclass(frozen=True)
class CandidateScore:
    candidate_id: str
    candidate_vector_digest: str
    disposition: CandidateDisposition
    reasons: Tuple[str, ...]
    expected_progress_ms: Optional[float] = None
    expected_transition_delay_ms: Optional[float] = None
    expected_objective_ms: Optional[float] = None
    per_root_expected_completion_ms: Tuple[Tuple[str, float], ...] = ()
    sample_objectives_ms: Tuple[Tuple[str, str, float], ...] = ()

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "candidate_vector_digest": self.candidate_vector_digest,
            "disposition": self.disposition.value,
            "reasons": list(self.reasons),
            "expected_progress_ms": self.expected_progress_ms,
            "expected_transition_delay_ms": self.expected_transition_delay_ms,
            "expected_objective_ms": self.expected_objective_ms,
            "per_root_expected_completion_ms": dict(
                self.per_root_expected_completion_ms
            ),
            "sample_objectives_ms": [
                {
                    "scenario_id": scenario_id,
                    "profile_block_id": profile_block_id,
                    "objective_ms": value,
                }
                for scenario_id, profile_block_id, value in self.sample_objectives_ms
            ],
        }


@dataclass(frozen=True)
class ExactAllocationResult:
    compiled_cut_digest: str
    current_vector_digest: str
    scores: Tuple[CandidateScore, ...]
    best_admitted_vector_digest: Optional[str]
    preference: ShadowPreference
    enumeration_complete: bool
    complete_over_declared_lattice: bool
    side_effects: bool = False

    @property
    def best_score(self) -> Optional[CandidateScore]:
        if self.best_admitted_vector_digest is None:
            return None
        return next(
            score
            for score in self.scores
            if score.candidate_vector_digest == self.best_admitted_vector_digest
        )

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.exact-shadow-allocation-result.v1",
            "compiled_cut_digest": self.compiled_cut_digest,
            "current_vector_digest": self.current_vector_digest,
            "scores": [score.to_mapping() for score in self.scores],
            "best_admitted_vector_digest": self.best_admitted_vector_digest,
            "preference": self.preference.value,
            "enumeration_complete": self.enumeration_complete,
            "complete_over_declared_lattice": self.complete_over_declared_lattice,
            "side_effects": False,
            "actuation": None,
            "exact_scope": (
                "exhaustive over the declared finite candidate lattice and admitted "
                "matched response blocks"
            ),
        }


class ExactShadowAllocator:
    """Exhaustively score a finite candidate lattice without actuating it."""

    _PROBABILITY_TOLERANCE = 1e-9

    def evaluate(
        self,
        compiled_cut: CompiledCut,
        *,
        current_vector_digest: str,
        envelopes: Sequence[CandidateResponseEnvelope],
    ) -> ExactAllocationResult:
        _require_text("current_vector_digest", current_vector_digest)
        if not envelopes:
            raise AllocatorError("exact allocation requires at least one candidate")
        by_digest = {}  # type: dict[str, CandidateResponseEnvelope]
        candidate_ids = set()
        for envelope in envelopes:
            digest = envelope.vector.digest
            if digest in by_digest:
                raise AllocatorError("duplicate candidate vector digest")
            if envelope.vector.candidate_id in candidate_ids:
                raise AllocatorError("duplicate candidate_id")
            by_digest[digest] = envelope
            candidate_ids.add(envelope.vector.candidate_id)
        if current_vector_digest not in by_digest:
            raise AllocatorError("current vector is absent from candidate lattice")

        current = by_digest[current_vector_digest]
        reference_state = current.physical_state_digest
        current_score, reference_support = self._score_candidate(
            compiled_cut,
            current,
            reference_state_digest=reference_state,
            reference_catalog_digest=current.response_catalog_digest,
            reference_support=None,
        )
        scores = [current_score]
        for envelope in sorted(
            (item for digest, item in by_digest.items() if digest != current_vector_digest),
            key=lambda item: item.vector.digest,
        ):
            score, _ = self._score_candidate(
                compiled_cut,
                envelope,
                reference_state_digest=reference_state,
                reference_catalog_digest=current.response_catalog_digest,
                reference_support=reference_support,
            )
            scores.append(score)

        admitted = [
            score
            for score in scores
            if score.disposition is CandidateDisposition.ADMITTED
        ]
        best = None  # type: Optional[CandidateScore]
        if admitted:
            best = min(
                admitted,
                key=lambda score: (
                    float(score.expected_objective_ms),
                    0 if score.candidate_vector_digest == current_vector_digest else 1,
                    score.candidate_vector_digest,
                ),
            )
        current_admitted = (
            current_score.disposition is CandidateDisposition.ADMITTED
        )
        if not current_admitted:
            preference = ShadowPreference.NO_ADMITTED_CURRENT
        elif best is not None and best.candidate_vector_digest != current_vector_digest:
            preference = ShadowPreference.ALTERNATIVE_BEST_ADMITTED
        else:
            preference = ShadowPreference.CURRENT_BEST_ADMITTED
        complete = all(
            score.disposition is not CandidateDisposition.UNKNOWN for score in scores
        )
        return ExactAllocationResult(
            compiled_cut_digest=compiled_cut.digest,
            current_vector_digest=current_vector_digest,
            scores=tuple(scores),
            best_admitted_vector_digest=(
                None if best is None else best.candidate_vector_digest
            ),
            preference=preference,
            enumeration_complete=complete,
            complete_over_declared_lattice=complete and best is not None,
        )

    def _score_candidate(
        self,
        compiled_cut: CompiledCut,
        envelope: CandidateResponseEnvelope,
        *,
        reference_state_digest: str,
        reference_catalog_digest: str,
        reference_support: Optional[Mapping[Tuple[str, str], float]],
    ) -> Tuple[CandidateScore, Optional[Mapping[Tuple[str, str], float]]]:
        base = {
            "candidate_id": envelope.vector.candidate_id,
            "candidate_vector_digest": envelope.vector.digest,
        }
        if envelope.feasibility is EstimateFeasibility.INFEASIBLE:
            return (
                CandidateScore(
                    **base,
                    disposition=CandidateDisposition.INFEASIBLE,
                    reasons=(envelope.reason or envelope.proof_class,),
                ),
                None,
            )
        reasons = []
        if envelope.feasibility is EstimateFeasibility.UNKNOWN:
            reasons.append(envelope.reason or "EPISTEMIC_RESPONSE_GAP")
        if envelope.compiled_cut_digest != compiled_cut.digest:
            reasons.append("STALE_COMPILED_CUT")
        if envelope.physical_state_digest != reference_state_digest:
            reasons.append("STALE_PHYSICAL_STATE")
        if envelope.response_catalog_digest != reference_catalog_digest:
            reasons.append("MIXED_RESPONSE_CATALOG_VERSION")
        if envelope.transition_coverage is TransitionCoverage.UNKNOWN:
            reasons.append("TRANSITION_RESPONSE_GAP")
        unauthorized = sorted(
            member.factor_id
            for member in compiled_cut.members
            if not member.response_value_admissible
        )
        if unauthorized:
            reasons.append("FACTOR_WITHOUT_RESPONSE_AUTHORITY")
        if envelope.feasibility is EstimateFeasibility.FEASIBLE and not envelope.samples:
            reasons.append("RESPONSE_SAMPLES_MISSING")
        support = {}  # type: dict[Tuple[str, str], float]
        required_members = {member.factor_id for member in compiled_cut.members}
        required_roots = {root.root_id for root in compiled_cut.roots}
        for sample in envelope.samples:
            if sample.key in support:
                reasons.append("DUPLICATE_MATCHED_SAMPLE")
            support[sample.key] = sample.probability
            if set(sample.member_response_ms) != required_members:
                reasons.append("FACTOR_RESPONSE_COVERAGE_MISMATCH")
            if not set(sample.member_ready_at_ms).issubset(required_members):
                reasons.append("FACTOR_READINESS_COVERAGE_MISMATCH")
            if (
                envelope.transition_coverage is TransitionCoverage.ACCOUNTED
                and set(sample.root_transition_delay_ms) != required_roots
            ):
                reasons.append("ROOT_TRANSITION_COVERAGE_MISMATCH")
        if envelope.samples and abs(sum(support.values()) - 1.0) > self._PROBABILITY_TOLERANCE:
            reasons.append("SAMPLE_PROBABILITY_NOT_NORMALIZED")
        if reference_support is not None:
            if set(support) != set(reference_support):
                reasons.append("UNMATCHED_SCENARIO_PROFILE_SUPPORT")
            elif any(
                abs(support[key] - reference_support[key])
                > self._PROBABILITY_TOLERANCE
                for key in support
            ):
                reasons.append("UNMATCHED_SCENARIO_PROBABILITY")
        if reasons:
            return (
                CandidateScore(
                    **base,
                    disposition=CandidateDisposition.UNKNOWN,
                    reasons=tuple(sorted(set(reasons))),
                ),
                support or None,
            )

        progress_expected = 0.0
        transition_expected = 0.0
        root_expected = {root.root_id: 0.0 for root in compiled_cut.roots}
        sample_objectives = []
        for sample in envelope.samples:
            member_values = sample.member_response_ms
            member_ready_at = sample.member_ready_at_ms
            root_delays = sample.root_transition_delay_ms
            sample_progress = 0.0
            sample_transition = 0.0
            for root in compiled_cut.roots:
                root_member_values = {
                    member.factor_id: [member_values[member.factor_id]]
                    for member in root.members
                }
                progress = root.compose(root_member_values, sample_count=1)[0]
                root_member_ready_at = {
                    member.factor_id: [
                        float(member_ready_at.get(member.factor_id, 0.0))
                    ]
                    for member in root.members
                }
                readiness_completion = root.compose_with_readiness(
                    root_member_values,
                    root_member_ready_at,
                    sample_count=1,
                )[0]
                transition = (
                    readiness_completion
                    - progress
                    + float(root_delays[root.root_id])
                )
                weighted_progress = root.root_weight * progress
                weighted_transition = root.root_weight * transition
                sample_progress += weighted_progress
                sample_transition += weighted_transition
                root_expected[root.root_id] += (
                    sample.probability
                    * (
                        readiness_completion
                        + float(root_delays[root.root_id])
                    )
                )
            sample_objective = sample_progress + sample_transition
            progress_expected += sample.probability * sample_progress
            transition_expected += sample.probability * sample_transition
            sample_objectives.append((*sample.key, sample_objective))
        return (
            CandidateScore(
                **base,
                disposition=CandidateDisposition.ADMITTED,
                reasons=(),
                expected_progress_ms=progress_expected,
                expected_transition_delay_ms=transition_expected,
                expected_objective_ms=progress_expected + transition_expected,
                per_root_expected_completion_ms=tuple(sorted(root_expected.items())),
                sample_objectives_ms=tuple(sample_objectives),
            ),
            support,
        )
