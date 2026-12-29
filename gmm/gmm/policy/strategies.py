"""
Allocation strategies for memory orchestration.
"""

from abc import ABC, abstractmethod
from typing import Dict, List

from ..registry import ComponentHandle
from ..types import PriorityTier


class AllocationStrategy(ABC):
    """Abstract base for allocation strategies."""

    @abstractmethod
    def compute_allocation(
        self,
        components: List[ComponentHandle],
        total_available: int
    ) -> Dict[str, int]:
        """Compute allocation for each component.

        Args:
            components: List of components to allocate for
            total_available: Total memory available

        Returns:
            Dictionary mapping component name to allocated bytes
        """
        raise NotImplementedError()


class PriorityBasedStrategy(AllocationStrategy):
    """Allocates based strictly on component priority.

    Higher priority components get their full max_limit before
    lower priority components get anything.
    """

    def compute_allocation(
        self,
        components: List[ComponentHandle],
        total_available: int
    ) -> Dict[str, int]:
        """Allocate memory strictly by priority order."""
        if not components or total_available <= 0:
            return {}

        # Sort by priority tier (lower value = higher priority)
        sorted_components = sorted(
            components,
            key=lambda h: h.memory_config.priority_tier.value
        )

        allocations: Dict[str, int] = {}
        remaining = total_available

        for handle in sorted_components:
            if remaining <= 0:
                allocations[handle.name] = handle.memory_config.min_guarantee
                continue

            # Try to give full max_limit
            desired = handle.memory_config.max_limit
            actual = min(desired, remaining)

            # But ensure minimum guarantee
            actual = max(actual, handle.memory_config.min_guarantee)

            allocations[handle.name] = actual
            remaining -= actual

        return allocations


class ProportionalStrategy(AllocationStrategy):
    """Allocates proportionally based on priority weights.

    Each component gets a share proportional to its priority weight.
    """

    def compute_allocation(
        self,
        components: List[ComponentHandle],
        total_available: int
    ) -> Dict[str, int]:
        """Allocate memory proportionally by priority weight."""
        if not components or total_available <= 0:
            return {}

        # Calculate weights (higher priority = higher weight)
        weights: Dict[str, float] = {}
        total_weight = 0.0

        for handle in components:
            # Weight is inverse of priority value + 1
            # Critical (0) -> weight 4, High (1) -> weight 3, etc.
            priority_value = handle.memory_config.priority_tier.value
            weight = 4.0 / (priority_value + 1)
            weights[handle.name] = weight
            total_weight += weight

        # Distribute proportionally
        allocations: Dict[str, int] = {}
        remaining = total_available

        for handle in components:
            weight = weights[handle.name]
            proportion = weight / total_weight

            # Base share
            share = int(total_available * proportion)

            # Apply limits
            share = min(share, handle.memory_config.max_limit)
            share = max(share, handle.memory_config.min_guarantee)

            allocations[handle.name] = share
            remaining -= share

        # Distribute any remaining (rounding errors) to highest priority
        if remaining > 0:
            sorted_components = sorted(
                components,
                key=lambda h: h.memory_config.priority_tier.value
            )
            for handle in sorted_components:
                if remaining <= 0:
                    break
                current = allocations[handle.name]
                max_limit = handle.memory_config.max_limit
                if current < max_limit:
                    extra = min(remaining, max_limit - current)
                    allocations[handle.name] += extra
                    remaining -= extra

        return allocations


class CooperativeStrategy(AllocationStrategy):
    """Cooperative strategy that balances fairness and priority.

    First ensures all minimum guarantees are met,
    then distributes remaining based on priority weights.
    """

    def compute_allocation(
        self,
        components: List[ComponentHandle],
        total_available: int
    ) -> Dict[str, int]:
        """Allocate memory cooperatively."""
        if not components or total_available <= 0:
            return {}

        allocations: Dict[str, int] = {}
        remaining = total_available

        # Phase 1: Ensure all minimum guarantees
        for handle in components:
            min_guarantee = handle.memory_config.min_guarantee
            allocations[handle.name] = min_guarantee
            remaining -= min_guarantee

        if remaining <= 0:
            # Not enough for everyone - this is a critical situation
            return allocations

        # Phase 2: Distribute remaining by priority weight
        weights: Dict[str, float] = {}
        total_weight = 0.0

        for handle in components:
            priority_value = handle.memory_config.priority_tier.value
            weight = 4.0 / (priority_value + 1)
            weights[handle.name] = weight
            total_weight += weight

        # Calculate how much each component can still receive
        room_to_max: Dict[str, int] = {}
        for handle in components:
            current = allocations[handle.name]
            room = handle.memory_config.max_limit - current
            room_to_max[handle.name] = room

        # Distribute remaining proportionally
        for handle in components:
            weight = weights[handle.name]
            proportion = weight / total_weight

            desired_additional = int(remaining * proportion)
            actual_additional = min(desired_additional, room_to_max[handle.name])

            allocations[handle.name] += actual_additional

        return allocations
