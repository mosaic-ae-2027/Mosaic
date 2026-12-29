"""Compile bounded, reserve-aware neighborhoods of exact budget vectors.

The compiler owns physical candidate geometry, not policy ranking.  One
directed neighbor grows a receiver by exactly one receiver-local allocation
unit and releases the minimum number of donor-local units required to fund
that growth together with the currently unassigned pool reserve.  This avoids
using the least common multiple of heterogeneous component units as the
online control step.

The multiscale form uses a declared receiver-local geometric ladder rather
than enumerating every page count.  It therefore exposes both low-transition
neighbors and candidates large enough to cross a residency boundary in one
common shadow epoch.  Runtime CMM previews remain downstream.  Consequently
every policy sees the same candidate superset, while a candidate that cannot
release its declared donor units at a particular cut is marked CMM-infeasible
rather than silently removed during generation.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Tuple

from gmm.runtime_scaling import RuntimeBudgetVector
from gmm.types import BudgetDomain


RESERVE_ACCOUNT = "__reserve__"


class ReserveAwareCandidateDomainError(ValueError):
    pass


def _positive_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ReserveAwareCandidateDomainError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_int(name: str, value: int) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ReserveAwareCandidateDomainError(
            f"{name} must be a nonnegative integer"
        )
    return int(value)


@dataclass(frozen=True)
class ComponentBudgetLattice:
    component_id: str
    current_budget_bytes: int
    lower_bound_bytes: int
    upper_bound_bytes: int
    allocation_unit_bytes: int
    feasible_points_bytes: Tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.component_id, str) or not self.component_id.strip():
            raise ReserveAwareCandidateDomainError(
                "component_id must be a nonempty string"
            )
        current = _nonnegative_int("current_budget_bytes", self.current_budget_bytes)
        lower = _nonnegative_int("lower_bound_bytes", self.lower_bound_bytes)
        upper = _nonnegative_int("upper_bound_bytes", self.upper_bound_bytes)
        unit = _positive_int("allocation_unit_bytes", self.allocation_unit_bytes)
        if not lower <= current <= upper:
            raise ReserveAwareCandidateDomainError(
                f"current budget is outside bounds: {self.component_id}"
            )
        points = tuple(int(value) for value in self.feasible_points_bytes)
        if points:
            if points != tuple(sorted(set(points))):
                raise ReserveAwareCandidateDomainError(
                    f"feasible points must be sorted and unique: {self.component_id}"
                )
            if points[0] != lower or points[-1] != upper:
                raise ReserveAwareCandidateDomainError(
                    f"feasible points must contain both bounds: {self.component_id}"
                )
            if current not in points:
                raise ReserveAwareCandidateDomainError(
                    f"current budget is outside the discrete domain: {self.component_id}"
                )
        elif (current - lower) % unit != 0:
            raise ReserveAwareCandidateDomainError(
                f"current budget is outside the local lattice: {self.component_id}"
            )

    @classmethod
    def from_budget_domain(
        cls,
        component_id: str,
        *,
        current_budget_bytes: int,
        domain: BudgetDomain,
    ) -> "ComponentBudgetLattice":
        """Bind a connector-published domain to one coherent current cut."""

        return cls(
            component_id=component_id,
            current_budget_bytes=int(current_budget_bytes),
            lower_bound_bytes=int(domain.minimum_bytes),
            upper_bound_bytes=int(domain.maximum_bytes),
            allocation_unit_bytes=int(domain.quantum_bytes),
            feasible_points_bytes=tuple(domain.discrete_points_bytes),
        )

    def contains(self, budget_bytes: int) -> bool:
        value = int(budget_bytes)
        if self.feasible_points_bytes:
            return value in self.feasible_points_bytes
        return (
            self.lower_bound_bytes <= value <= self.upper_bound_bytes
            and (value - self.lower_bound_bytes) % self.allocation_unit_bytes == 0
        )

    def nearest_release_target(self, required_bytes: int) -> int | None:
        """Return the largest feasible target releasing at least ``required``."""

        required = _positive_int("required release bytes", required_bytes)
        current = int(self.current_budget_bytes)
        if self.feasible_points_bytes:
            return next(
                (
                    point
                    for point in reversed(self.feasible_points_bytes)
                    if point < current and current - point >= required
                ),
                None,
            )
        unit = int(self.allocation_unit_bytes)
        release_units = (required + unit - 1) // unit
        target = current - release_units * unit
        return target if target >= int(self.lower_bound_bytes) else None


@dataclass(frozen=True)
class ReserveAwareBudgetCandidate:
    candidate_id: str
    budgets: Tuple[Tuple[str, int], ...]
    reserve_bytes: int
    donor_component_id: str | None
    receiver_component_id: str | None
    donor_release_units: int
    receiver_growth_units: int
    funding_ledger: Tuple[Tuple[str, str, int], ...]

    @property
    def by_component(self) -> dict[str, int]:
        return dict(self.budgets)

    def runtime_vector(self) -> RuntimeBudgetVector:
        return RuntimeBudgetVector.create(self.candidate_id, self.by_component)

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "candidate_id": self.candidate_id,
            "budgets": self.by_component,
            "reserve_bytes": self.reserve_bytes,
            "donor_component_id": self.donor_component_id,
            "receiver_component_id": self.receiver_component_id,
            "donor_release_units": self.donor_release_units,
            "receiver_growth_units": self.receiver_growth_units,
            "funding_ledger": [
                {"source": source, "destination": destination, "bytes": moved}
                for source, destination, moved in self.funding_ledger
            ],
        }


def _funding_ledger(
    donor: str | None,
    receiver: str,
    released_bytes: int,
    growth_bytes: int,
) -> Tuple[Tuple[str, str, int], ...]:
    rows = []
    matched = min(released_bytes, growth_bytes)
    if donor is not None and matched > 0:
        rows.append((donor, receiver, matched))
    if released_bytes > matched:
        if donor is None:
            raise ReserveAwareCandidateDomainError("reserve cannot release donor bytes")
        rows.append((donor, RESERVE_ACCOUNT, released_bytes - matched))
    if growth_bytes > matched:
        rows.append((RESERVE_ACCOUNT, receiver, growth_bytes - matched))
    return tuple(rows)


def compile_minimal_directed_domain(
    components: Tuple[ComponentBudgetLattice, ...],
    *,
    pool_budget_bytes: int,
    control_candidate_id: str = "control",
    candidate_aliases: Mapping[Tuple[str, str], str] | None = None,
) -> Tuple[ReserveAwareBudgetCandidate, ...]:
    """Return control plus the minimum exact neighbor for each direction.

    If existing reserve alone funds one receiver unit, the compiler emits one
    reserve-funded neighbor for that receiver.  Otherwise it emits one
    neighbor per feasible donor, using the fewest donor units that make the
    receiver's one-unit growth byte-safe.  Donor-only reserve accumulation is
    excluded because, without a receiver benefit, it is dominated by control
    in the one-step objective.
    """

    aliases = {
        (donor, receiver, 1): alias
        for (donor, receiver), alias in dict(candidate_aliases or {}).items()
    }
    return compile_multiscale_directed_domain(
        components,
        pool_budget_bytes=pool_budget_bytes,
        growth_units_by_receiver={
            item.component_id: (1,) for item in components
        },
        control_candidate_id=control_candidate_id,
        candidate_aliases=aliases,
    )


def bounded_geometric_growth_units(max_units: int) -> Tuple[int, ...]:
    """Return 1,2,4,... plus the declared endpoint when it is not a power of two."""

    maximum = _positive_int("max_units", max_units)
    values = []
    value = 1
    while value <= maximum:
        values.append(value)
        value *= 2
    if values[-1] != maximum:
        values.append(maximum)
    return tuple(values)


def compile_bounded_component_domain(
    components: Tuple[ComponentBudgetLattice, ...],
    *,
    pool_budget_bytes: int,
    control_candidate_id: str = "control",
    minimum_service_budgets: Mapping[str, int] | None = None,
) -> Tuple[ReserveAwareBudgetCandidate, ...]:
    """Compile the standard multiscale neighborhood from public CMM domains.

    Interval components advertise a bounded geometric ladder in their local
    allocation unit.  Discrete components advertise their explicit points.
    This is candidate geometry only; every generated vector is subsequently
    evaluated by the same component-neutral quote allocator.
    """

    floor_hints = {
        str(component): _nonnegative_int("minimum service budget", value)
        for component, value in dict(minimum_service_budgets or {}).items()
    }
    unknown_hints = set(floor_hints) - {
        component.component_id for component in components
    }
    if unknown_hints:
        raise ReserveAwareCandidateDomainError(
            "service-floor hints reference unknown components: "
            + ", ".join(sorted(unknown_hints))
        )
    pool = _positive_int("pool_budget_bytes", pool_budget_bytes)
    current_total = sum(int(component.current_budget_bytes) for component in components)
    if current_total > pool:
        raise ReserveAwareCandidateDomainError(
            "current component budgets overcommit the global pool"
        )
    reserve = pool - current_total

    def lowest_service_feasible_target(component: ComponentBudgetLattice) -> int:
        floor = max(
            int(component.lower_bound_bytes),
            int(floor_hints.get(component.component_id, 0)),
        )
        if component.feasible_points_bytes:
            return next(
                point for point in component.feasible_points_bytes if point >= floor
            )
        lower = int(component.lower_bound_bytes)
        unit = int(component.allocation_unit_bytes)
        return lower + max(0, (floor - lower + unit - 1) // unit) * unit

    targets = {}
    for component in components:
        current = int(component.current_budget_bytes)
        if component.feasible_points_bytes:
            component_targets = set(
                point
                for point in component.feasible_points_bytes
                if point > current
            )
        else:
            maximum_units = (
                int(component.upper_bound_bytes) - current
            ) // int(component.allocation_unit_bytes)
            component_targets = set(
                current + units * int(component.allocation_unit_bytes)
                for units in bounded_geometric_growth_units(maximum_units)
            ) if maximum_units > 0 else set()

            # The receiver-domain endpoint can be globally unreachable even
            # though a larger transfer than the last power-of-two rung is
            # feasible from one donor.  Include that exact pool-feasible
            # endpoint so policy is not silently capped at q16/q32 merely by
            # geometric enumeration.  This uses only public byte lattices,
            # reserve, and opaque service floors; it is independent of
            # component type and does not combine multiple donors in one
            # transaction.
            maximum_single_donor_release = max(
                (
                    int(donor.current_budget_bytes)
                    - lowest_service_feasible_target(donor)
                    for donor in components
                    if donor.component_id != component.component_id
                ),
                default=0,
            )
            fundable_growth = min(
                int(component.upper_bound_bytes) - current,
                reserve + maximum_single_donor_release,
            )
            fundable_units = (
                fundable_growth // int(component.allocation_unit_bytes)
            )
            if fundable_units > 0:
                component_targets.add(
                    current
                    + fundable_units * int(component.allocation_unit_bytes)
                )

        # A dynamic service floor is generic CMM feedback, not component
        # geometry.  Include the smallest local lattice point that restores
        # feasibility.  Without this point, a geometric 1/2/4/8 ladder can
        # over-allocate a receiver by almost 2x (for example, +8 units for a
        # +5-unit floor) and needlessly evict a donor.
        floor = int(floor_hints.get(component.component_id, 0))
        if floor > current:
            if component.feasible_points_bytes:
                floor_target = next(
                    (
                        point
                        for point in component.feasible_points_bytes
                        if point >= floor
                    ),
                    None,
                )
            else:
                lower = int(component.lower_bound_bytes)
                unit = int(component.allocation_unit_bytes)
                floor_target = lower + max(
                    0, (floor - lower + unit - 1) // unit
                ) * unit
                if floor_target > int(component.upper_bound_bytes):
                    floor_target = None
            if floor_target is not None and floor_target > current:
                component_targets.add(int(floor_target))
        targets[component.component_id] = tuple(sorted(component_targets))
    return compile_targeted_directed_domain(
        components,
        pool_budget_bytes=pool_budget_bytes,
        target_budgets_by_receiver=targets,
        control_candidate_id=control_candidate_id,
    )


def compile_multiscale_directed_domain(
    components: Tuple[ComponentBudgetLattice, ...],
    *,
    pool_budget_bytes: int,
    growth_units_by_receiver: Mapping[str, Tuple[int, ...]],
    control_candidate_id: str = "control",
    candidate_aliases: Mapping[Tuple[str, str, int], str] | None = None,
) -> Tuple[ReserveAwareBudgetCandidate, ...]:
    """Return control plus Pareto-minimal funding for declared growth scales.

    Each requested scale grows one receiver by that many receiver-local units.
    Existing reserve is consumed first; if it is insufficient, each feasible
    donor contributes the minimum whole number of its own units.  The caller
    controls the small scale set (normally a geometric ladder bounded by a
    transition envelope), while this compiler preserves byte conservation.
    """

    component_ids = {component.component_id for component in components}
    unknown_receivers = set(growth_units_by_receiver) - component_ids
    if unknown_receivers:
        raise ReserveAwareCandidateDomainError(
            "growth ladder references unknown receivers: "
            + ", ".join(sorted(unknown_receivers))
        )

    target_budgets = {
        component.component_id: tuple(
            int(component.current_budget_bytes)
            + _positive_int("receiver_growth_units", value)
            * int(component.allocation_unit_bytes)
            for value in growth_units_by_receiver.get(component.component_id, ())
        )
        for component in components
    }
    return compile_targeted_directed_domain(
        components,
        pool_budget_bytes=pool_budget_bytes,
        target_budgets_by_receiver=target_budgets,
        control_candidate_id=control_candidate_id,
        candidate_aliases=candidate_aliases,
    )


def compile_targeted_directed_domain(
    components: Tuple[ComponentBudgetLattice, ...],
    *,
    pool_budget_bytes: int,
    target_budgets_by_receiver: Mapping[str, Tuple[int, ...]],
    control_candidate_id: str = "control",
    candidate_aliases: Mapping[Tuple[str, str, int], str] | None = None,
) -> Tuple[ReserveAwareBudgetCandidate, ...]:
    """Compile one common neighborhood over interval and discrete CMM domains.

    Targets are public byte points supplied by each CMM.  The compiler does
    not know whether a discrete jump represents model residency or whether an
    interval unit represents cache pages, IVF lists, or another local object.
    It consumes reserve first and otherwise selects the smallest feasible
    donor release that funds the receiver target.
    """

    pool = _positive_int("pool_budget_bytes", pool_budget_bytes)
    if not components:
        raise ReserveAwareCandidateDomainError("component domain must not be empty")
    by_name = {item.component_id: item for item in components}
    if len(by_name) != len(components):
        raise ReserveAwareCandidateDomainError("component ids must be unique")
    aliases = dict(candidate_aliases or {})
    unknown_receivers = set(target_budgets_by_receiver) - set(by_name)
    if unknown_receivers:
        raise ReserveAwareCandidateDomainError(
            "growth ladder references unknown receivers: "
            + ", ".join(sorted(unknown_receivers))
        )
    targets_by_receiver = {}
    for receiver_name in by_name:
        raw_targets = target_budgets_by_receiver.get(receiver_name, ())
        values = tuple(
            _nonnegative_int("receiver target budget", value)
            for value in raw_targets
        )
        if len(values) != len(set(values)):
            raise ReserveAwareCandidateDomainError(
                f"receiver targets must be unique: {receiver_name}"
            )
        receiver = by_name[receiver_name]
        if any(
            value <= int(receiver.current_budget_bytes)
            or not receiver.contains(value)
            for value in values
        ):
            raise ReserveAwareCandidateDomainError(
                f"receiver target is outside its upward domain: {receiver_name}"
            )
        targets_by_receiver[receiver_name] = tuple(sorted(values))
    current = {
        name: int(item.current_budget_bytes) for name, item in sorted(by_name.items())
    }
    current_total = sum(current.values())
    if current_total > pool:
        raise ReserveAwareCandidateDomainError(
            "current component budgets overcommit the global pool"
        )
    current_reserve = pool - current_total
    candidates = [
        ReserveAwareBudgetCandidate(
            candidate_id=control_candidate_id,
            budgets=tuple(current.items()),
            reserve_bytes=current_reserve,
            donor_component_id=None,
            receiver_component_id=None,
            donor_release_units=0,
            receiver_growth_units=0,
            funding_ledger=(),
        )
    ]

    for receiver_name, receiver in sorted(by_name.items()):
        for receiver_target in targets_by_receiver[receiver_name]:
            growth = receiver_target - int(receiver.current_budget_bytes)
            growth_units = (
                growth // int(receiver.allocation_unit_bytes)
                if growth % int(receiver.allocation_unit_bytes) == 0
                else growth
            )
            if current_reserve >= growth:
                budgets = dict(current)
                budgets[receiver_name] = receiver_target
                candidate_id = aliases.get(
                    (RESERVE_ACCOUNT, receiver_name, growth_units),
                    f"{receiver_name}_up_q{growth_units}_from_reserve",
                )
                candidates.append(
                    ReserveAwareBudgetCandidate(
                        candidate_id=candidate_id,
                        budgets=tuple(sorted(budgets.items())),
                        reserve_bytes=current_reserve - growth,
                        donor_component_id=None,
                        receiver_component_id=receiver_name,
                        donor_release_units=0,
                        receiver_growth_units=growth_units,
                        funding_ledger=_funding_ledger(
                            None, receiver_name, 0, growth
                        ),
                    )
                )
                continue

            deficit = growth - current_reserve
            for donor_name, donor in sorted(by_name.items()):
                if donor_name == receiver_name:
                    continue
                donor_target = donor.nearest_release_target(deficit)
                if donor_target is None:
                    continue
                release = int(donor.current_budget_bytes) - donor_target
                unit = int(donor.allocation_unit_bytes)
                release_units = release // unit if release % unit == 0 else release
                budgets = dict(current)
                budgets[donor_name] = donor_target
                budgets[receiver_name] = receiver_target
                reserve = current_reserve + release - growth
                candidate_id = aliases.get(
                    (donor_name, receiver_name, growth_units),
                    (
                        f"{receiver_name}_up_q{growth_units}_from_"
                        f"{donor_name}_down_q{release_units}"
                    ),
                )
                candidates.append(
                    ReserveAwareBudgetCandidate(
                        candidate_id=candidate_id,
                        budgets=tuple(sorted(budgets.items())),
                        reserve_bytes=reserve,
                        donor_component_id=donor_name,
                        receiver_component_id=receiver_name,
                        donor_release_units=release_units,
                        receiver_growth_units=growth_units,
                        funding_ledger=_funding_ledger(
                            donor_name, receiver_name, release, growth
                        ),
                    )
                )

    ids = [item.candidate_id for item in candidates]
    if len(ids) != len(set(ids)):
        raise ReserveAwareCandidateDomainError("candidate ids must be unique")
    for candidate in candidates:
        if sum(candidate.by_component.values()) + candidate.reserve_bytes != pool:
            raise ReserveAwareCandidateDomainError(
                f"candidate does not conserve the global pool: {candidate.candidate_id}"
            )
    return tuple(candidates)
