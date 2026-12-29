"""Closed CMM quote-provider boundary consumed by the global allocator.

The provider may inspect arbitrary native state inside a component adapter.
Only a feasible byte domain and target certificates cross this boundary.  In
particular, the protocol has no weight/KV/IVF discriminator: those are local
lowering choices, not GMM policy inputs.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence, runtime_checkable

from cmm.quote import PrivateTargetBudgetPreview
from cmm.service_quote import ComponentExpectedServiceQuote
from gmm.types import BudgetDomain


class ComponentQuoteProviderError(ValueError):
    pass


@runtime_checkable
class ComponentServiceQuoteCertificate(Protocol):
    """Legacy-compatible service certificate consumed by expected-cost code."""

    @property
    def quote(self) -> ComponentExpectedServiceQuote: ...


@runtime_checkable
class ComponentTargetQuoteCertificate(Protocol):
    """Complete structural certificate for a component target."""

    @property
    def preview(self) -> PrivateTargetBudgetPreview: ...

    @property
    def service_quote(self) -> ComponentExpectedServiceQuote: ...


@dataclass(frozen=True)
class ClosedTargetQuoteCertificate:
    """Immutable target certificate used by an already-lowered CMM cut.

    Runtime CMMs normally construct their own richer private certificate
    objects.  This minimal carrier lets an existing adapter publish the same
    preview and service quote through the common provider boundary without
    teaching the GMM how that adapter produced either value.
    """

    preview: PrivateTargetBudgetPreview
    service_quote: ComponentExpectedServiceQuote
    semantic_service_quote: ComponentExpectedServiceQuote | None = None

    @property
    def quote(self) -> ComponentExpectedServiceQuote:
        """Retain the legacy service-certificate view during migration."""

        return self.service_quote

    def service_quote_for_arm(self, arm: str) -> ComponentExpectedServiceQuote:
        """Return the OS-only or AMS-augmented local service curve.

        Both quotes are produced by the owning CMM from the same physical cut.
        The global allocator sees only component-neutral seconds; it neither
        receives the semantic inputs nor knows how the CMM lowered them.
        """

        if arm == "OURS_OS" or self.semantic_service_quote is None:
            return self.service_quote
        if arm == "OURS_FULL":
            return self.semantic_service_quote
        raise ComponentQuoteProviderError(f"unsupported quote arm: {arm}")


@dataclass(frozen=True)
class ComponentQuoteCut:
    """One coherent, read-only response curve returned by a local CMM."""

    component_instance_id: str
    budget_domain: BudgetDomain
    source_budget_bytes: int
    semantic_epoch: int
    physical_epoch: str
    cut_monotonic_ns: int
    certificates: Mapping[int, ComponentTargetQuoteCertificate]

    def __post_init__(self) -> None:
        component = str(self.component_instance_id)
        if not component:
            raise ComponentQuoteProviderError("component id must be nonempty")
        if not self.budget_domain.contains(int(self.source_budget_bytes)):
            raise ComponentQuoteProviderError(
                "source budget is outside the CMM-published domain"
            )
        if self.semantic_epoch < 0 or self.cut_monotonic_ns <= 0:
            raise ComponentQuoteProviderError("quote cut epochs are invalid")
        if not self.physical_epoch:
            raise ComponentQuoteProviderError("physical epoch must be nonempty")
        if not self.certificates:
            raise ComponentQuoteProviderError("quote cut cannot be empty")
        for target, certificate in self.certificates.items():
            if not self.budget_domain.contains(int(target)):
                raise ComponentQuoteProviderError(
                    f"target {target} is outside the CMM-published domain"
                )
            preview = certificate.preview
            service_quotes = (certificate.service_quote,)
            semantic_service = getattr(
                certificate, "semantic_service_quote", None
            )
            if semantic_service is not None:
                service_quotes += (semantic_service,)
            identities = {
                preview.component_instance_id,
                component,
                *(service.component_instance_id for service in service_quotes),
            }
            if len(identities) != 1:
                raise ComponentQuoteProviderError("certificate component mismatch")
            if any(
                service.source_budget_bytes != self.source_budget_bytes
                for service in service_quotes
            ) or preview.source_budget_bytes != self.source_budget_bytes:
                raise ComponentQuoteProviderError("certificate source mismatch")
            if preview.target_budget_bytes != target or any(
                service.target_budget_bytes != target
                for service in service_quotes
            ):
                raise ComponentQuoteProviderError("certificate target mismatch")
            if preview.semantic_epoch != self.semantic_epoch or any(
                service.semantic_epoch != self.semantic_epoch
                for service in service_quotes
            ):
                raise ComponentQuoteProviderError("certificate semantic epoch mismatch")
            if preview.physical_epoch != self.physical_epoch or any(
                service.physical_epoch != self.physical_epoch
                for service in service_quotes
            ):
                raise ComponentQuoteProviderError("certificate physical epoch mismatch")

    def certificate(self, target_budget_bytes: int) -> ComponentTargetQuoteCertificate:
        try:
            return self.certificates[int(target_budget_bytes)]
        except KeyError as exc:
            raise ComponentQuoteProviderError(
                f"target {target_budget_bytes} was not quoted by the CMM"
            ) from exc


@runtime_checkable
class ComponentQuoteProvider(Protocol):
    """Logical CMM endpoint; implementations remain component-local."""

    @property
    def component_instance_id(self) -> str: ...

    def get_budget_domain(self) -> BudgetDomain: ...

    def quote_targets(
        self,
        target_budget_bytes: Sequence[int],
        *,
        cut_monotonic_ns: int,
    ) -> ComponentQuoteCut: ...


@dataclass(frozen=True)
class ClosedComponentQuoteProvider:
    """Read-only provider over one coherent, already-materialized CMM cut."""

    cut: ComponentQuoteCut

    @property
    def component_instance_id(self) -> str:
        return self.cut.component_instance_id

    def get_budget_domain(self) -> BudgetDomain:
        return self.cut.budget_domain

    def quote_targets(
        self,
        target_budget_bytes: Sequence[int],
        *,
        cut_monotonic_ns: int,
    ) -> ComponentQuoteCut:
        if int(cut_monotonic_ns) != int(self.cut.cut_monotonic_ns):
            raise ComponentQuoteProviderError(
                "requested cut time does not match the closed CMM cut"
            )
        targets = tuple(sorted({int(value) for value in target_budget_bytes}))
        if not targets:
            raise ComponentQuoteProviderError("target set cannot be empty")
        certificates = {
            target: self.cut.certificate(target) for target in targets
        }
        return ComponentQuoteCut(
            component_instance_id=self.cut.component_instance_id,
            budget_domain=self.cut.budget_domain,
            source_budget_bytes=self.cut.source_budget_bytes,
            semantic_epoch=self.cut.semantic_epoch,
            physical_epoch=self.cut.physical_epoch,
            cut_monotonic_ns=self.cut.cut_monotonic_ns,
            certificates=certificates,
        )
