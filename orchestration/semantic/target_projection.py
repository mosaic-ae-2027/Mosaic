"""Project a semantic budget target onto currently reclaimable CMM geometry.

The PL allocator may prefer a complete target that the donor cannot reach at
the current scheduler-safe cut.  This module does not weaken that target and
does not pretend that an incomplete shrink is executable.  It derives the
Pareto-minimal, byte-conserving intermediate vectors supported by the donor's
reported exact-reclaim envelope.  Every derived vector still requires its own
target-specific CMM preview before transaction compilation.

The current multi-LLM stage deliberately supports one donor and one receiver.
General multi-component flow allocation is deferred until this mechanism is
validated without changing the paper's treatment scope.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Tuple


class ExactTargetProjectionError(ValueError):
    pass


def _positive_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ExactTargetProjectionError(f"{name} must be a positive integer")
    return int(value)


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ExactTargetProjectionError(
            f"{name} must be a nonnegative integer"
        )
    return int(value)


@dataclass(frozen=True)
class ProjectedBudgetTransfer:
    candidate_id: str
    desired_target_id: str
    donor_component_id: str
    receiver_component_id: str
    donor_reclaim_units: int
    receiver_growth_units: int
    budgets: Tuple[Tuple[str, int], ...]
    reserve_bytes: int
    progress_fraction: float
    desired_target_reached: bool

    @property
    def by_component(self) -> Mapping[str, int]:
        return dict(self.budgets)

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "desired_target_id": self.desired_target_id,
            "donor_component_id": self.donor_component_id,
            "receiver_component_id": self.receiver_component_id,
            "donor_reclaim_units": self.donor_reclaim_units,
            "receiver_growth_units": self.receiver_growth_units,
            "budgets": self.by_component,
            "reserve_bytes": self.reserve_bytes,
            "progress_fraction": self.progress_fraction,
            "desired_target_reached": self.desired_target_reached,
            "target_specific_cmm_revalidation_required": True,
            "side_effects": False,
        }


@dataclass(frozen=True)
class _ReclaimBound:
    """Budget-level reclaimability derived from an exact physical preview."""

    budget_reclaim_units: int
    budget_slack_units: int
    physical_reclaim_required_units: int
    physical_reclaim_feasible_units: int
    status: str


def _reclaim_bound(
    preview: Mapping[str, Any],
    *,
    source_budget_bytes: int,
    desired_budget_bytes: int,
    allocation_unit_bytes: int,
) -> _ReclaimBound:
    """Return a proposal bound, never transaction authority."""

    source_units = source_budget_bytes // allocation_unit_bytes
    desired_units = desired_budget_bytes // allocation_unit_bytes
    desired_reclaim = source_units - desired_units
    if desired_reclaim <= 0:
        raise ExactTargetProjectionError("preview component is not a donor")
    if int(preview.get("target_budget_bytes", -1)) != desired_budget_bytes:
        raise ExactTargetProjectionError("preview is not bound to desired target")
    if int(preview.get("target_num_pages", -1)) != desired_units:
        raise ExactTargetProjectionError("preview target page count is inconsistent")
    public = preview.get("public_phys")
    if not isinstance(public, Mapping):
        return _ReclaimBound(
            budget_reclaim_units=0,
            budget_slack_units=0,
            physical_reclaim_required_units=0,
            physical_reclaim_feasible_units=0,
            status=f"CMM_PREVIEW_{preview.get('status') or 'UNAVAILABLE'}",
        )
    current_pages = _nonnegative_int(
        "current in-use pages", public.get("current_inuse_pages")
    )
    if current_pages > source_units:
        return _ReclaimBound(0, 0, 0, 0, "CMM_INUSE_EXCEEDS_BUDGET")
    budget_slack = source_units - current_pages
    physical_required = max(0, current_pages - desired_units)
    if int(public.get("requested_reclaim_pages", -1)) != physical_required:
        return _ReclaimBound(
            0,
            budget_slack,
            physical_required,
            0,
            "CMM_REQUESTED_RECLAIM_MISMATCH",
        )
    status = str(preview.get("status") or "")
    complete = bool(public.get("complete_scan", False))
    feasible = _nonnegative_int(
        "feasible reclaim pages", public.get("feasible_reclaim_pages")
    )
    if status == "NOOP" and complete:
        # The target already lies above current physical occupancy.  CMM has
        # no pages to evict, but that is an exact *positive* budget result:
        # every source-budget page above the target is unused slack and can be
        # returned to the global pool.  Treating NOOP as zero reclaimability
        # incorrectly suppresses receiver growth during a phase transition.
        if physical_required != 0 or feasible != 0:
            return _ReclaimBound(
                0,
                budget_slack,
                physical_required,
                feasible,
                "CMM_NOOP_PHYSICAL_STATE_INCONSISTENT",
            )
        if budget_slack < desired_reclaim:
            raise ExactTargetProjectionError(
                "NOOP preview cannot underfund desired budget reclaim"
            )
        return _ReclaimBound(
            budget_reclaim_units=desired_reclaim,
            budget_slack_units=budget_slack,
            physical_reclaim_required_units=0,
            physical_reclaim_feasible_units=0,
            status="FULL_TARGET_BUDGET_SLACK",
        )
    if status == "EXACT_EVICTABLE_ONLY" and complete:
        if feasible < physical_required:
            raise ExactTargetProjectionError(
                "exact preview cannot under-report desired reclaim"
            )
        return _ReclaimBound(
            budget_reclaim_units=desired_reclaim,
            budget_slack_units=budget_slack,
            physical_reclaim_required_units=physical_required,
            physical_reclaim_feasible_units=feasible,
            status="FULL_TARGET_EXACT",
        )
    if status == "INSUFFICIENT_EVICTABLE_ONLY" and complete:
        physical_budget_reclaim = min(
            budget_slack + feasible, desired_reclaim
        )
        raw_minimum_safe = public.get("minimum_safe_target_budget_bytes")
        if (
            isinstance(raw_minimum_safe, int)
            and not isinstance(raw_minimum_safe, bool)
            and raw_minimum_safe >= 0
        ):
            minimum_safe_units = (
                int(raw_minimum_safe) + allocation_unit_bytes - 1
            ) // allocation_unit_bytes
            safe_budget_reclaim = max(0, source_units - minimum_safe_units)
            return _ReclaimBound(
                budget_reclaim_units=min(
                    physical_budget_reclaim,
                    safe_budget_reclaim,
                ),
                budget_slack_units=budget_slack,
                physical_reclaim_required_units=physical_required,
                physical_reclaim_feasible_units=feasible,
                status="PARTIAL_PHYSICAL_AND_CMM_SAFE_RECLAIM_ENVELOPE",
            )
        return _ReclaimBound(
            budget_reclaim_units=physical_budget_reclaim,
            budget_slack_units=budget_slack,
            physical_reclaim_required_units=physical_required,
            physical_reclaim_feasible_units=feasible,
            status="PARTIAL_RECLAIM_ENVELOPE",
        )
    if status == "NO_COMPLETE_EVICTABLE_PLAN":
        # Failure to construct a complete eviction set does not invalidate
        # budget pages that are already above physical in-use.  Those pages
        # require no eviction at all.  Intersect that slack with the CMM's
        # opaque admission-safe budget and revalidate the derived near target
        # exactly; never infer reclaimability from an incomplete page set.
        raw_minimum_safe = public.get("minimum_safe_target_budget_bytes")
        if (
            isinstance(raw_minimum_safe, int)
            and not isinstance(raw_minimum_safe, bool)
            and raw_minimum_safe >= 0
        ):
            minimum_safe_units = (
                int(raw_minimum_safe) + allocation_unit_bytes - 1
            ) // allocation_unit_bytes
            safe_budget_reclaim = max(0, source_units - minimum_safe_units)
            return _ReclaimBound(
                budget_reclaim_units=min(
                    desired_reclaim,
                    budget_slack,
                    safe_budget_reclaim,
                ),
                budget_slack_units=budget_slack,
                physical_reclaim_required_units=physical_required,
                physical_reclaim_feasible_units=0,
                status="PARTIAL_BUDGET_SLACK_AND_CMM_SAFE_RECLAIM_ENVELOPE",
            )
    if status == "ADMISSION_UNSAFE" and complete:
        # The desired target is below the CMM's current service-safety
        # frontier.  This is not an all-or-nothing failure: the component can
        # still release every whole budget unit above that opaque byte bound.
        # Intersect it with the independently reported physical reclaim
        # envelope and require a fresh exact preview for the resulting
        # intermediate target.  No request/KV/session semantics escape the
        # component adapter through this contract.
        raw_minimum_safe = public.get("minimum_safe_target_budget_bytes")
        if (
            not isinstance(raw_minimum_safe, int)
            or isinstance(raw_minimum_safe, bool)
            or raw_minimum_safe < 0
        ):
            return _ReclaimBound(
                0,
                budget_slack,
                physical_required,
                feasible,
                "CMM_SAFE_TARGET_BOUND_UNAVAILABLE",
            )
        minimum_safe_units = (
            int(raw_minimum_safe) + allocation_unit_bytes - 1
        ) // allocation_unit_bytes
        safe_budget_reclaim = max(0, source_units - minimum_safe_units)
        return _ReclaimBound(
            budget_reclaim_units=min(
                desired_reclaim,
                budget_slack + feasible,
                safe_budget_reclaim,
            ),
            budget_slack_units=budget_slack,
            physical_reclaim_required_units=physical_required,
            physical_reclaim_feasible_units=feasible,
            status="PARTIAL_CMM_SAFE_RECLAIM_ENVELOPE",
        )
    return _ReclaimBound(
        0,
        budget_slack,
        physical_required,
        feasible,
        f"CMM_PREVIEW_{status or 'UNKNOWN'}",
    )


def project_desired_target(
    *,
    desired_target_id: str,
    current_budgets: Mapping[str, int],
    desired_budgets: Mapping[str, int],
    allocation_unit_bytes: Mapping[str, int],
    pool_budget_bytes: int,
    current_reserve_bytes: int,
    desired_donor_preview: Mapping[str, Any],
) -> Mapping[str, Any]:
    """Derive intermediate vectors between the incumbent and desired target.

    Existing reserve funds receiver pages first.  For each receiver growth,
    the donor contributes the minimum whole number of donor-local page groups.
    Donor-only reserve accumulation is excluded because it makes no progress
    toward semantic residency.  The returned set is deterministic and depends
    only on page geometry, the desired target, and current CMM reclaimability.
    """

    if not isinstance(desired_target_id, str) or not desired_target_id.strip():
        raise ExactTargetProjectionError("desired target id must be nonempty")
    current = {str(k): _positive_int("current budget", v) for k, v in current_budgets.items()}
    desired = {str(k): _positive_int("desired budget", v) for k, v in desired_budgets.items()}
    units = {str(k): _positive_int("allocation unit", v) for k, v in allocation_unit_bytes.items()}
    if not current or set(current) != set(desired) or set(current) != set(units):
        raise ExactTargetProjectionError("budget and geometry domains differ")
    pool = _positive_int("pool budget", pool_budget_bytes)
    reserve = _nonnegative_int("current reserve", current_reserve_bytes)
    if sum(current.values()) + reserve != pool:
        raise ExactTargetProjectionError("current vector does not conserve pool")
    desired_reserve = pool - sum(desired.values())
    if desired_reserve < 0:
        raise ExactTargetProjectionError("desired vector overcommits pool")
    for component in current:
        if current[component] % units[component] or desired[component] % units[component]:
            raise ExactTargetProjectionError(
                f"budget is outside component lattice: {component}"
            )
    donors = [name for name in current if desired[name] < current[name]]
    receivers = [name for name in current if desired[name] > current[name]]
    unchanged = [name for name in current if desired[name] == current[name]]
    if len(donors) != 1 or len(receivers) != 1 or unchanged:
        raise ExactTargetProjectionError(
            "current stage requires exactly one donor and one receiver"
        )
    donor = donors[0]
    receiver = receivers[0]
    donor_unit = units[donor]
    receiver_unit = units[receiver]
    desired_donor_units = (current[donor] - desired[donor]) // donor_unit
    desired_receiver_units = (desired[receiver] - current[receiver]) // receiver_unit
    reclaim = _reclaim_bound(
        desired_donor_preview,
        source_budget_bytes=current[donor],
        desired_budget_bytes=desired[donor],
        allocation_unit_bytes=donor_unit,
    )
    candidates = []
    for growth_units in range(1, desired_receiver_units + 1):
        growth_bytes = growth_units * receiver_unit
        donor_bytes_needed = max(0, growth_bytes - reserve)
        reclaim_units = (
            donor_bytes_needed + donor_unit - 1
        ) // donor_unit
        if (
            reclaim_units > reclaim.budget_reclaim_units
            or reclaim_units > desired_donor_units
        ):
            continue
        released = reclaim_units * donor_unit
        projected_reserve = reserve + released - growth_bytes
        if projected_reserve < 0:
            raise AssertionError("projection funding became negative")
        row = dict(current)
        row[donor] -= released
        row[receiver] += growth_bytes
        if sum(row.values()) + projected_reserve != pool:
            raise AssertionError("projected vector does not conserve pool")
        if not (
            desired[donor] <= row[donor] <= current[donor]
            and current[receiver] <= row[receiver] <= desired[receiver]
        ):
            raise AssertionError("projected vector left desired path")
        reached = row == desired and projected_reserve == desired_reserve
        candidates.append(
            ProjectedBudgetTransfer(
                candidate_id=(
                    f"projected:{desired_target_id}:"
                    f"g{growth_units}:d{reclaim_units}"
                ),
                desired_target_id=desired_target_id,
                donor_component_id=donor,
                receiver_component_id=receiver,
                donor_reclaim_units=reclaim_units,
                receiver_growth_units=growth_units,
                budgets=tuple(sorted(row.items())),
                reserve_bytes=projected_reserve,
                progress_fraction=growth_units / desired_receiver_units,
                desired_target_reached=reached,
            )
        )
    return {
        "schema_version": "ame.exact-target-projection.v1",
        "desired_target_id": desired_target_id,
        "donor_component_id": donor,
        "receiver_component_id": receiver,
        "desired_donor_reclaim_units": desired_donor_units,
        "desired_receiver_growth_units": desired_receiver_units,
        "reported_reclaim_bound_units": reclaim.budget_reclaim_units,
        "budget_slack_units": reclaim.budget_slack_units,
        "physical_reclaim_required_units": (
            reclaim.physical_reclaim_required_units
        ),
        "physical_reclaim_feasible_units": (
            reclaim.physical_reclaim_feasible_units
        ),
        "reclaim_envelope_status": reclaim.status,
        "candidate_count": len(candidates),
        "candidates": candidates,
        "maximal_candidate_id": (
            None if not candidates else candidates[-1].candidate_id
        ),
        "selection_authority": (
            "PL_RERANKS_PROJECTED_SET_AFTER_TARGET_SPECIFIC_CMM_PREVIEW"
        ),
        "target_specific_cmm_revalidation_required": True,
        "uses_future_trace_suffix": False,
        "side_effects": False,
    }
