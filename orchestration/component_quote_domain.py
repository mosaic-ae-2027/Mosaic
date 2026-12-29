"""Assemble heterogeneous CMM quote cuts over one global candidate domain.

This module is the last trusted lowering layer before the component-opaque
allocator.  It matches candidates to closed target certificates by component
ID and bytes only; it never dispatches on component kind or native state.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from cmm.provider import (
    ClosedComponentQuoteProvider,
    ClosedTargetQuoteCertificate,
    ComponentQuoteCut,
    ComponentQuoteProvider,
    ComponentServiceQuoteCertificate,
    ComponentTargetQuoteCertificate,
)
from cmm.service_quote import ComponentExpectedServiceQuote
from gmm.online.candidates import (
    ComponentBudgetLattice,
    ReserveAwareBudgetCandidate,
    compile_bounded_component_domain,
)
from gmm.types import BudgetDomain
from orchestration.quote_evaluator import PrivateGlobalBudgetPreview


class ComponentQuoteDomainError(ValueError):
    pass


@dataclass(frozen=True)
class _ServiceCertificate:
    quote: ComponentExpectedServiceQuote


def close_private_global_quote_domain(
    candidates: Sequence[PrivateGlobalBudgetPreview],
    service_certificates: Mapping[
        tuple[str, str] | tuple[str, str, str],
        ComponentServiceQuoteCertificate,
    ],
) -> tuple[
    tuple[ReserveAwareBudgetCandidate, ...],
    tuple[ClosedComponentQuoteProvider, ...],
]:
    """Publish an existing private quote surface as component-local cuts.

    This is a migration bridge for adapters such as KVCached that already
    lower complete target previews.  It is intentionally lossless: candidate
    IDs, budgets, reserve accounting, previews, and service certificates are
    reused verbatim.  Any inconsistent duplicate target or arm-specific
    service model is rejected rather than silently normalized.
    """

    private_domain = tuple(candidates)
    if not private_domain:
        raise ComponentQuoteDomainError("private quote domain is empty")
    component_ids = tuple(
        sorted(
            preview.component_instance_id
            for preview in private_domain[0].component_previews
        )
    )
    expected_components = set(component_ids)
    if any(
        {preview.component_instance_id for preview in candidate.component_previews}
        != expected_components
        for candidate in private_domain
    ):
        raise ComponentQuoteDomainError("private candidate component sets differ")

    public_candidates = tuple(
        ReserveAwareBudgetCandidate(
            candidate_id=candidate.candidate_id,
            budgets=tuple(
                sorted(
                    (
                        preview.component_instance_id,
                        int(preview.target_budget_bytes),
                    )
                    for preview in candidate.component_previews
                )
            ),
            reserve_bytes=int(candidate.reserve_bytes),
            donor_component_id=None,
            receiver_component_id=None,
            donor_release_units=0,
            receiver_growth_units=0,
            funding_ledger=(),
        )
        for candidate in private_domain
    )

    providers = []
    for component in component_ids:
        by_target: dict[int, ClosedTargetQuoteCertificate] = {}
        source_budget = None
        semantic_epoch = None
        physical_epoch = None
        cut_ns = None
        for candidate in private_domain:
            preview = next(
                row
                for row in candidate.component_previews
                if row.component_instance_id == component
            )
            service_by_arm = []
            for arm in ("OURS_OS", "OURS_FULL"):
                service = service_certificates.get(
                    (arm, candidate.candidate_id, component),
                    service_certificates.get((candidate.candidate_id, component)),
                )
                if service is None:
                    raise ComponentQuoteDomainError(
                        "component service certificate is missing"
                    )
                service_by_arm.append(service.quote)
            if service_by_arm[0] != service_by_arm[1]:
                raise ComponentQuoteDomainError(
                    "component service quote differs by policy arm"
                )
            certificate = ClosedTargetQuoteCertificate(
                preview=preview,
                service_quote=service_by_arm[0],
            )
            target = int(preview.target_budget_bytes)
            incumbent = by_target.get(target)
            if incumbent is not None and incumbent != certificate:
                raise ComponentQuoteDomainError(
                    "duplicate component target has inconsistent certificates"
                )
            by_target[target] = certificate
            values = (
                int(preview.source_budget_bytes),
                int(preview.semantic_epoch),
                str(preview.physical_epoch),
                int(preview.cut_monotonic_ns),
            )
            if source_budget is None:
                source_budget, semantic_epoch, physical_epoch, cut_ns = values
            elif values != (
                source_budget,
                semantic_epoch,
                physical_epoch,
                cut_ns,
            ):
                raise ComponentQuoteDomainError(
                    "component targets do not form one coherent CMM cut"
                )
        points = tuple(sorted(set(by_target) | {int(source_budget)}))
        domain = BudgetDomain(
            minimum_bytes=points[0],
            maximum_bytes=points[-1],
            quantum_bytes=1,
            discrete_points_bytes=points,
        )
        providers.append(
            ClosedComponentQuoteProvider(
                ComponentQuoteCut(
                    component_instance_id=component,
                    budget_domain=domain,
                    source_budget_bytes=int(source_budget),
                    semantic_epoch=int(semantic_epoch),
                    physical_epoch=str(physical_epoch),
                    cut_monotonic_ns=int(cut_ns),
                    certificates=by_target,
                )
            )
        )
    return public_candidates, tuple(providers)


def compile_component_provider_domain(
    providers: Sequence[ComponentQuoteProvider],
    current_budgets: Mapping[str, int],
    *,
    pool_budget_bytes: int,
    control_candidate_id: str = "control",
    minimum_service_budgets: Mapping[str, int] | None = None,
) -> tuple[ReserveAwareBudgetCandidate, ...]:
    """Compile one public candidate lattice from arbitrary CMM providers.

    Component-local allocation units enter only through ``BudgetDomain``.
    Consequently an atomic dense CMM and a quantized sparse CMM use the same
    candidate compiler as execution-state CMMs without a type branch.
    """

    rows = tuple(providers)
    by_component = {provider.component_instance_id: provider for provider in rows}
    if not rows or len(by_component) != len(rows):
        raise ComponentQuoteDomainError(
            "CMM provider set must be nonempty and uniquely identified"
        )
    if set(current_budgets) != set(by_component):
        raise ComponentQuoteDomainError(
            "current budgets and CMM provider component sets differ"
        )
    lattices = tuple(
        ComponentBudgetLattice.from_budget_domain(
            component,
            current_budget_bytes=int(current_budgets[component]),
            domain=by_component[component].get_budget_domain(),
        )
        for component in sorted(by_component)
    )
    return compile_bounded_component_domain(
        lattices,
        pool_budget_bytes=int(pool_budget_bytes),
        control_candidate_id=control_candidate_id,
        minimum_service_budgets=minimum_service_budgets,
    )


def assemble_component_quote_domain(
    candidates: Sequence[ReserveAwareBudgetCandidate],
    cuts: Mapping[str, ComponentQuoteCut],
) -> tuple[
    tuple[PrivateGlobalBudgetPreview, ...],
    Mapping[tuple[str, str], ComponentTargetQuoteCertificate],
]:
    """Bind candidate byte vectors to one coherent quote cut per CMM."""

    domain = tuple(candidates)
    if not domain:
        raise ComponentQuoteDomainError("candidate domain is empty")
    component_ids = set(domain[0].by_component)
    if set(cuts) != component_ids:
        raise ComponentQuoteDomainError("candidate and CMM component sets differ")
    if any(set(candidate.by_component) != component_ids for candidate in domain):
        raise ComponentQuoteDomainError("candidate component sets differ")
    # Semantic generations are CMM-local clocks. Two execution-state CMMs
    # backed by one program journal often share a number, whereas an execution
    # CMM and a weight CMM advance on different lifecycle events. Requiring
    # numerical equality would therefore reject a coherent heterogeneous cut.
    # The controller supplies one cut time to every provider; each certificate
    # retains and validates its own local semantic epoch.
    cut_times = {cut.cut_monotonic_ns for cut in cuts.values()}
    if len(cut_times) != 1:
        raise ComponentQuoteDomainError("CMM cuts do not share a control cut")

    private_candidates = []
    certificates = {}
    for candidate in domain:
        previews = []
        for component, target in sorted(candidate.by_component.items()):
            certificate = cuts[component].certificate(target)
            previews.append(certificate.preview)
            certificates[(candidate.candidate_id, component)] = certificate
            service_for_arm = getattr(certificate, "service_quote_for_arm", None)
            if callable(service_for_arm):
                for arm in ("OURS_OS", "OURS_FULL"):
                    certificates[(arm, candidate.candidate_id, component)] = (
                        _ServiceCertificate(service_for_arm(arm))
                    )
        private_candidates.append(
            PrivateGlobalBudgetPreview(
                candidate_id=candidate.candidate_id,
                pool_budget_bytes=sum(candidate.by_component.values())
                + int(candidate.reserve_bytes),
                reserve_bytes=int(candidate.reserve_bytes),
                component_previews=tuple(previews),
            )
        )
    return tuple(private_candidates), certificates
