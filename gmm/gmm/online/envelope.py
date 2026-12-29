"""Component-neutral accounting from physical GPU capacity to elastic budget.

The allocator ranks only budgets that CMMs can change. Immutable runtime
allocations and operator safety reserve are deployment facts and must be
removed before candidate compilation. This module deliberately carries only
names and bytes; it does not classify components or interpret fixed memory.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence


class PhysicalMemoryEnvelopeError(ValueError):
    pass


@dataclass(frozen=True)
class PhysicalMemoryEnvelope:
    physical_capacity_bytes: int
    safety_reserve_bytes: int
    fixed_reservations: tuple[tuple[str, int], ...]

    def __post_init__(self) -> None:
        capacity = int(self.physical_capacity_bytes)
        reserve = int(self.safety_reserve_bytes)
        rows = tuple((str(name), int(value)) for name, value in self.fixed_reservations)
        if capacity <= 0 or reserve < 0:
            raise PhysicalMemoryEnvelopeError(
                "physical capacity must be positive and reserve nonnegative"
            )
        if any(not name or value < 0 for name, value in rows):
            raise PhysicalMemoryEnvelopeError(
                "fixed reservations require nonempty names and nonnegative bytes"
            )
        if rows != tuple(sorted(rows)) or len({name for name, _ in rows}) != len(rows):
            raise PhysicalMemoryEnvelopeError(
                "fixed reservations must be sorted and uniquely identified"
            )
        if reserve + sum(value for _, value in rows) >= capacity:
            raise PhysicalMemoryEnvelopeError(
                "fixed reservations and safety reserve exhaust physical memory"
            )

    @property
    def fixed_reservation_bytes(self) -> int:
        return sum(value for _, value in self.fixed_reservations)

    @property
    def elastic_pool_bytes(self) -> int:
        return (
            int(self.physical_capacity_bytes)
            - int(self.safety_reserve_bytes)
            - int(self.fixed_reservation_bytes)
        )

    def validate_elastic_allocation(self, budgets: Mapping[str, int]) -> int:
        values = {str(name): int(value) for name, value in budgets.items()}
        if not values or any(not name or value < 0 for name, value in values.items()):
            raise PhysicalMemoryEnvelopeError(
                "elastic allocation must contain nonnegative component budgets"
            )
        used = sum(values.values())
        if used > self.elastic_pool_bytes:
            raise PhysicalMemoryEnvelopeError(
                "elastic component budgets exceed the physical memory envelope"
            )
        return self.elastic_pool_bytes - used

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.physical-memory-envelope.v1",
            "physical_capacity_bytes": int(self.physical_capacity_bytes),
            "safety_reserve_bytes": int(self.safety_reserve_bytes),
            "fixed_reservation_bytes": int(self.fixed_reservation_bytes),
            "fixed_reservations": dict(self.fixed_reservations),
            "elastic_pool_bytes": int(self.elastic_pool_bytes),
            "component_kinds_visible": False,
        }


def compile_physical_memory_envelope(
    *,
    physical_capacity_bytes: int,
    safety_reserve_bytes: int = 0,
    fixed_reservations: Mapping[str, int] | Sequence[tuple[str, int]] = (),
) -> PhysicalMemoryEnvelope:
    rows = (
        fixed_reservations.items()
        if isinstance(fixed_reservations, Mapping)
        else fixed_reservations
    )
    return PhysicalMemoryEnvelope(
        physical_capacity_bytes=int(physical_capacity_bytes),
        safety_reserve_bytes=int(safety_reserve_bytes),
        fixed_reservations=tuple(
            sorted((str(name), int(value)) for name, value in rows)
        ),
    )
