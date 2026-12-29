"""Pure Ours-OS/Ours-Full shadow evaluation over closed component quotes."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple

from gmm.online.contracts import (
    GenericBudgetAllocation,
    GlobalBudgetCandidate,
    rank_global_budget_candidates,
)
from ams import SemanticResidencyIntent
from cmm.quote import (
    OURS_FULL,
    OURS_OS,
    ComponentLocalQuoteCertificate,
    PrivateTargetBudgetPreview,
    lower_component_budget_quote,
)


class QuoteEvaluationError(ValueError):
    pass


@dataclass(frozen=True)
class PrivateGlobalBudgetPreview:
    """Experiment-local component previews for one global candidate."""

    candidate_id: str
    pool_budget_bytes: int
    reserve_bytes: int
    component_previews: Tuple[PrivateTargetBudgetPreview, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.candidate_id, str) or not self.candidate_id:
            raise QuoteEvaluationError("candidate id must be nonempty")
        if (
            not isinstance(self.pool_budget_bytes, int)
            or isinstance(self.pool_budget_bytes, bool)
            or self.pool_budget_bytes <= 0
        ):
            raise QuoteEvaluationError("pool budget must be positive")
        if (
            not isinstance(self.reserve_bytes, int)
            or isinstance(self.reserve_bytes, bool)
            or self.reserve_bytes < 0
        ):
            raise QuoteEvaluationError("reserve must be nonnegative")
        components = [
            item.component_instance_id for item in self.component_previews
        ]
        if not components or len(components) != len(set(components)):
            raise QuoteEvaluationError(
                "candidate previews must contain unique components"
            )
        total = (
            sum(item.target_budget_bytes for item in self.component_previews)
            + self.reserve_bytes
        )
        if total != self.pool_budget_bytes:
            raise QuoteEvaluationError("candidate does not conserve pool bytes")


@dataclass(frozen=True)
class QuoteEvaluation:
    ours_os: GenericBudgetAllocation
    ours_full: GenericBudgetAllocation
    certificates: Mapping[
        str, Mapping[str, Mapping[str, ComponentLocalQuoteCertificate]]
    ]
    ablation_invariant_verified: bool

    @property
    def selection_disagreement(self) -> bool:
        return (
            self.ours_os.selected_candidate_id
            != self.ours_full.selected_candidate_id
        )

    def to_mapping(self) -> Mapping[str, Any]:
        recovery_deltas = {}
        lowering_audit = {}
        for candidate_id, arms in sorted(self.certificates.items()):
            os_by_component = arms[OURS_OS]
            full_by_component = arms[OURS_FULL]
            recovery_deltas[candidate_id] = {
                component: {
                    "lower_seconds": (
                        full_by_component[component].quote.recovery_debt.lower
                        - os_by_component[component].quote.recovery_debt.lower
                    ),
                    "upper_seconds": (
                        full_by_component[component].quote.recovery_debt.upper
                        - os_by_component[component].quote.recovery_debt.upper
                    ),
                }
                for component in sorted(os_by_component)
            }
            lowering_audit[candidate_id] = {
                component: {
                    "recovery_effect_count": (
                        full_by_component[component].recovery_effect_count
                    ),
                    "semantically_matched_effect_count": (
                        full_by_component[
                            component
                        ].semantically_matched_effect_count
                    ),
                    "positive_recovery_lower_effect_count": (
                        full_by_component[
                            component
                        ].positive_recovery_lower_effect_count
                    ),
                    "native_effect_identity_exposed": False,
                }
                for component in sorted(full_by_component)
            }
        return {
            "schema_version": "ame.component-opaque-quote-evaluation.v1",
            "information_boundary": "CLOSED_COMPONENT_BUDGET_QUOTES_ONLY",
            "ours_os": self.ours_os.to_mapping(),
            "ours_full": self.ours_full.to_mapping(),
            "selection_disagreement": self.selection_disagreement,
            "ablation_invariant_verified": self.ablation_invariant_verified,
            "recovery_debt_delta_full_minus_os": recovery_deltas,
            "experiment_only_lowering_audit": lowering_audit,
            "lowering_audit_visible_to_allocator": False,
            "allowed_arm_difference": "RECOVERY_DEBT_ONLY",
            "uses_future_observation": False,
            "actuation": None,
            "side_effects": False,
        }


def _assert_ablation_invariant(
    os_certificate: ComponentLocalQuoteCertificate,
    full_certificate: ComponentLocalQuoteCertificate,
) -> None:
    os_quote = os_certificate.quote
    full_quote = full_certificate.quote
    same = (
        os_quote.component_instance_id == full_quote.component_instance_id
        and os_quote.source_budget_bytes == full_quote.source_budget_bytes
        and os_quote.target_budget_bytes == full_quote.target_budget_bytes
        and os_quote.service_debt == full_quote.service_debt
        and os_quote.transition_cost == full_quote.transition_cost
        and os_quote.feasibility == full_quote.feasibility
        and os_quote.semantic_epoch == full_quote.semantic_epoch
        and os_quote.physical_epoch == full_quote.physical_epoch
        and os_quote.private_effect_set_digest
        == full_quote.private_effect_set_digest
    )
    if not same:
        raise QuoteEvaluationError(
            "Ours-OS and Ours-Full differ outside recovery debt"
        )


def evaluate_budget_quotes(
    candidates: Sequence[PrivateGlobalBudgetPreview],
    intents: Sequence[SemanticResidencyIntent],
    *,
    current_candidate_id: str,
    hysteresis_seconds: float = 0.0,
) -> QuoteEvaluation:
    """Evaluate both arms from identical private previews, without actuation."""

    domain = tuple(candidates)
    if not domain:
        raise QuoteEvaluationError("quote candidate domain cannot be empty")
    ids = [item.candidate_id for item in domain]
    if len(ids) != len(set(ids)):
        raise QuoteEvaluationError("quote candidate ids must be unique")
    component_domains = {
        tuple(
            sorted(
                item.component_instance_id
                for item in candidate.component_previews
            )
        )
        for candidate in domain
    }
    pools = {item.pool_budget_bytes for item in domain}
    if len(component_domains) != 1 or len(pools) != 1:
        raise QuoteEvaluationError("quote domain mixes components or pools")

    intents_by_component: dict[str, list[SemanticResidencyIntent]] = {}
    for intent in intents:
        intents_by_component.setdefault(intent.component_instance_id, []).append(
            intent
        )

    public_by_arm = {OURS_OS: [], OURS_FULL: []}
    certificates = {}
    for candidate in domain:
        arms = {OURS_OS: {}, OURS_FULL: {}}
        for preview in candidate.component_previews:
            component_intents = tuple(
                intents_by_component.get(preview.component_instance_id, ())
            )
            os_certificate = lower_component_budget_quote(
                preview, component_intents, arm=OURS_OS
            )
            full_certificate = lower_component_budget_quote(
                preview, component_intents, arm=OURS_FULL
            )
            _assert_ablation_invariant(os_certificate, full_certificate)
            arms[OURS_OS][preview.component_instance_id] = os_certificate
            arms[OURS_FULL][preview.component_instance_id] = full_certificate
        certificates[candidate.candidate_id] = arms
        for arm in (OURS_OS, OURS_FULL):
            public_by_arm[arm].append(
                GlobalBudgetCandidate(
                    candidate_id=candidate.candidate_id,
                    pool_budget_bytes=candidate.pool_budget_bytes,
                    reserve_bytes=candidate.reserve_bytes,
                    quotes=tuple(
                        arms[arm][component].quote
                        for component in sorted(arms[arm])
                    ),
                )
            )

    return QuoteEvaluation(
        ours_os=rank_global_budget_candidates(
            public_by_arm[OURS_OS],
            current_candidate_id=current_candidate_id,
            hysteresis_seconds=hysteresis_seconds,
        ),
        ours_full=rank_global_budget_candidates(
            public_by_arm[OURS_FULL],
            current_candidate_id=current_candidate_id,
            hysteresis_seconds=hysteresis_seconds,
        ),
        certificates=certificates,
        ablation_invariant_verified=True,
    )
