"""Stateful, component-neutral ledger for exact-return GPU-memory loans.

An individual resize delta is not the semantic loan: several actions may lend,
repay, and lend again while one exact-return obligation remains live.  This
ledger records byte positions from obligated donors to borrowers across
committed actions.  It consumes only component budgets and aggregate
exact-return residency mass; it does not know what private state occupies the
bytes.
"""

from __future__ import annotations

import copy
import math
from dataclasses import dataclass
from typing import Any, Mapping, Tuple


class SemanticLoanLedgerError(ValueError):
    pass


def _budgets(value: Mapping[str, Any]) -> dict[str, int]:
    if not isinstance(value, Mapping) or not value:
        raise SemanticLoanLedgerError("budget vector is empty")
    result = {}
    for component, raw in value.items():
        if not isinstance(component, str) or not component:
            raise SemanticLoanLedgerError("budget component is invalid")
        if not isinstance(raw, int) or isinstance(raw, bool) or raw <= 0:
            raise SemanticLoanLedgerError("budget bytes must be positive integers")
        result[component] = raw
    return result


def _mass(value: Mapping[str, Any], domain: set[str]) -> dict[str, float]:
    result = {}
    for component, raw in value.items():
        if component not in domain:
            raise SemanticLoanLedgerError(
                "exact-return component is outside the budget domain"
            )
        number = float(raw)
        if not math.isfinite(number) or number < 0.0:
            raise SemanticLoanLedgerError("exact-return mass is invalid")
        if number > 0.0:
            result[component] = number
    return result


@dataclass(frozen=True)
class SemanticLoanPosition:
    donor_component_id: str
    borrower_component_id: str
    bytes: int

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "donor_component_id": self.donor_component_id,
            "borrower_component_id": self.borrower_component_id,
            "bytes": self.bytes,
        }


@dataclass(frozen=True)
class SemanticLoanProjection:
    source_budgets: Mapping[str, int]
    target_budgets: Mapping[str, int]
    active_exact_return_mass: Mapping[str, float]
    positions: Tuple[SemanticLoanPosition, ...]
    new_loan_bytes: int
    repaid_loan_bytes: int

    @property
    def outstanding_loan_bytes(self) -> int:
        return sum(item.bytes for item in self.positions)

    @property
    def required_revocable_bytes_by_borrower(self) -> Mapping[str, int]:
        result: dict[str, int] = {}
        for item in self.positions:
            result[item.borrower_component_id] = (
                result.get(item.borrower_component_id, 0) + item.bytes
            )
        return dict(sorted(result.items()))

    @property
    def outstanding_bytes_by_donor(self) -> Mapping[str, int]:
        result: dict[str, int] = {}
        for item in self.positions:
            result[item.donor_component_id] = (
                result.get(item.donor_component_id, 0) + item.bytes
            )
        return dict(sorted(result.items()))

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.semantic-loan-projection.v1",
            "source_budgets": dict(sorted(self.source_budgets.items())),
            "target_budgets": dict(sorted(self.target_budgets.items())),
            "active_exact_return_mass": dict(
                sorted(self.active_exact_return_mass.items())
            ),
            "positions": [item.to_mapping() for item in self.positions],
            "new_loan_bytes": self.new_loan_bytes,
            "repaid_loan_bytes": self.repaid_loan_bytes,
            "outstanding_loan_bytes": self.outstanding_loan_bytes,
            "required_revocable_bytes_by_borrower": (
                self.required_revocable_bytes_by_borrower
            ),
            "outstanding_bytes_by_donor": self.outstanding_bytes_by_donor,
            "future_trace_suffix_used": False,
            "component_type_used": False,
            "native_component_state_used": False,
            "page_count_used": False,
        }


class SemanticLoanLedger:
    """Track byte loans until their donor's exact-return mass retires."""

    def __init__(self) -> None:
        self._current_budgets: dict[str, int] | None = None
        self._active_mass: dict[str, float] = {}
        self._positions: dict[tuple[str, str], int] = {}

    @property
    def current_budgets(self) -> Mapping[str, int] | None:
        return None if self._current_budgets is None else dict(self._current_budgets)

    def observe(
        self,
        *,
        current_budgets: Mapping[str, Any],
        exact_return_mass: Mapping[str, Any],
    ) -> None:
        budgets = _budgets(current_budgets)
        if self._current_budgets is None:
            self._current_budgets = budgets
        elif budgets != self._current_budgets:
            raise SemanticLoanLedgerError(
                "observed budgets changed without a committed ledger action"
            )
        mass = _mass(exact_return_mass, set(budgets))
        retired = set(self._active_mass) - set(mass)
        if retired:
            self._positions = {
                edge: value
                for edge, value in self._positions.items()
                if edge[0] not in retired
            }
        self._active_mass = mass

    def preview(self, target_budgets: Mapping[str, Any]) -> SemanticLoanProjection:
        if self._current_budgets is None:
            raise SemanticLoanLedgerError("ledger has not observed a budget vector")
        target = _budgets(target_budgets)
        source = self._current_budgets
        if set(target) != set(source) or sum(target.values()) != sum(source.values()):
            raise SemanticLoanLedgerError("candidate must conserve the budget pool")
        reductions = {
            component: source[component] - target[component]
            for component in source
            if target[component] < source[component]
        }
        increases = {
            component: target[component] - source[component]
            for component in source
            if target[component] > source[component]
        }
        positions = copy.deepcopy(self._positions)
        remaining_reductions = dict(reductions)
        remaining_increases = dict(increases)
        repaid = 0

        # Repay existing loans first.  A borrower's reduction can restore the
        # donor only when the same candidate increases that donor's budget.
        for (donor, borrower), outstanding in sorted(positions.items()):
            amount = min(
                outstanding,
                remaining_reductions.get(borrower, 0),
                remaining_increases.get(donor, 0),
            )
            if amount <= 0:
                continue
            positions[(donor, borrower)] -= amount
            remaining_reductions[borrower] -= amount
            remaining_increases[donor] -= amount
            repaid += amount
        positions = {edge: value for edge, value in positions.items() if value > 0}

        # Only the still-unmatched reduction of an obligated donor creates a
        # new semantic loan.  Deterministic matching suffices because bytes are
        # fungible and the exact donor/borrower edge is retained afterward.
        created = 0
        for donor in sorted(remaining_reductions):
            if donor not in self._active_mass:
                continue
            available = remaining_reductions[donor]
            for borrower in sorted(remaining_increases):
                if borrower == donor or available <= 0:
                    continue
                amount = min(available, remaining_increases[borrower])
                if amount <= 0:
                    continue
                edge = (donor, borrower)
                positions[edge] = positions.get(edge, 0) + amount
                available -= amount
                remaining_increases[borrower] -= amount
                created += amount
            remaining_reductions[donor] = available

        rows = tuple(
            SemanticLoanPosition(donor, borrower, value)
            for (donor, borrower), value in sorted(positions.items())
        )
        return SemanticLoanProjection(
            source_budgets=dict(source),
            target_budgets=target,
            active_exact_return_mass=dict(self._active_mass),
            positions=rows,
            new_loan_bytes=created,
            repaid_loan_bytes=repaid,
        )

    def commit(self, projection: SemanticLoanProjection) -> None:
        if self._current_budgets is None or dict(projection.source_budgets) != (
            self._current_budgets
        ):
            raise SemanticLoanLedgerError("projection source is stale")
        if dict(projection.active_exact_return_mass) != self._active_mass:
            raise SemanticLoanLedgerError("projection semantic mass is stale")
        self._current_budgets = dict(projection.target_budgets)
        self._positions = {
            (item.donor_component_id, item.borrower_component_id): item.bytes
            for item in projection.positions
        }
