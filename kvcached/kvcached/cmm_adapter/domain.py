"""Publish a KVCached-local byte domain through the generic CMM contract."""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, Mapping

from gmm.types import BudgetDomain
from kvcached.integration.sglang.ame_cmm_state_stamp import (
    commit_cmm_state_request,
    wait_cmm_state_terminal,
)


class KVCachedBudgetDomainError(ValueError):
    pass


@dataclass(frozen=True)
class CapturedKVCachedBudgetDomain:
    component_instance_id: str
    source_budget_bytes: int
    physical_epoch: str
    domain: BudgetDomain


def budget_domain_from_state_stamp(
    state_stamp: Mapping[str, Any],
    *,
    maximum_budget_bytes: int | None = None,
    minimum_page_groups: int = 1,
) -> CapturedKVCachedBudgetDomain:
    """Close native page geometry into an interval of feasible byte targets.

    The startup state stamp is the CMM's native virtual-address ceiling.
    ``maximum_budget_bytes`` may impose a smaller deployment ceiling, but it
    cannot enlarge that native domain.  The result exposes only byte bounds
    and a quantum; page/token geometry remains inside this KVCached adapter.
    """

    if not isinstance(state_stamp, Mapping):
        raise KVCachedBudgetDomainError("KVCached state stamp is absent")
    physical = state_stamp.get("physical_state")
    if not isinstance(physical, Mapping):
        raise KVCachedBudgetDomainError("KVCached physical state is absent")
    component = str(physical.get("component_instance_id") or "")
    geometry = physical.get("geometry")
    budget = physical.get("budget")
    if not component or not isinstance(geometry, Mapping) or not isinstance(budget, Mapping):
        raise KVCachedBudgetDomainError("KVCached state identity or geometry is absent")
    quantum = int(geometry.get("page_group_bytes") or 0)
    source = int(budget.get("actual_bytes", -1))
    groups = int(minimum_page_groups)
    if quantum <= 0 or source <= 0 or groups <= 0:
        raise KVCachedBudgetDomainError("KVCached budget geometry is invalid")
    raw_maximum = source
    if maximum_budget_bytes is not None:
        raw_maximum = min(source, int(maximum_budget_bytes))
    maximum = raw_maximum // quantum * quantum
    minimum = groups * quantum
    if maximum < minimum:
        raise KVCachedBudgetDomainError("KVCached deployment ceiling is below its minimum")
    physical_epoch = str(
        physical.get("physical_state_digest")
        or state_stamp.get("physical_state_digest")
        or ""
    )
    if not physical_epoch:
        raise KVCachedBudgetDomainError("KVCached physical epoch is absent")
    return CapturedKVCachedBudgetDomain(
        component_instance_id=component,
        source_budget_bytes=source,
        physical_epoch=physical_epoch,
        domain=BudgetDomain(minimum, maximum, quantum_bytes=quantum),
    )


def capture_kvcached_budget_domain(
    *,
    ipc_name: str,
    component_instance_id: str,
    timeout_seconds: float = 10.0,
    maximum_budget_bytes: int | None = None,
    minimum_page_groups: int = 1,
) -> CapturedKVCachedBudgetDomain:
    """Capture one scheduler-safe state stamp and publish its byte domain."""

    capture_id = f"budget-domain:{time.monotonic_ns()}"
    commit_cmm_state_request(
        ipc_name,
        capture_id=capture_id,
        component_instance_id=component_instance_id,
    )
    terminal = wait_cmm_state_terminal(
        ipc_name,
        capture_id=capture_id,
        component_instance_id=component_instance_id,
        timeout_s=float(timeout_seconds),
        poll_interval_s=0.001,
    )
    if terminal.get("status") != "OBSERVED":
        raise KVCachedBudgetDomainError("KVCached domain capture did not converge")
    return budget_domain_from_state_stamp(
        terminal["state_stamp"],
        maximum_budget_bytes=maximum_budget_bytes,
        minimum_page_groups=minimum_page_groups,
    )
