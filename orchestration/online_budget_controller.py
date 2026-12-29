#!/usr/bin/env python3
"""Execute component-opaque receding budget actions."""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kvcached.cmm_adapter.runtime import (  # noqa: E402
    KVCachedComponentBinding,
    KVCachedRuntimeAdapter,
)
from kvcached.cmm_adapter.transition import (  # noqa: E402
    bind_kvcached_transitions,
)
from orchestration.io import (  # noqa: E402
    atomic_write_json,
    load_json_object,
    semantic_identity,
    target_from_public_quote,
)
from orchestration.model_pair import (  # noqa: E402
    _load_contract,
    experiment_components,
)
from ams.journal import (  # noqa: E402
    AppendOnlyOnlineSemanticEpochJournal,
)
from gmm.online.runtime import (  # noqa: E402
    execute_journaled_runtime_transaction,
)
from gmm.online.transaction import (  # noqa: E402
    BudgetTransactionError,
)
from gmm.online.policy import (  # noqa: E402
    CONFIDENCE_BOUNDED_BYTE_PROBE,
    DIRECT_FEASIBLE_GLOBAL_TARGET,
    ExpectedCostRecedingPolicyError,
    FULL_GLOBAL_MINIMIZER,
    MINIMUM_BYTE_DESCENT_STEP,
    OS_SANCTIONED_SEMANTIC_GUARD,
    OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT,
    OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
    OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT,
    RecedingExpectedCostDecision,
    RecedingExpectedCostPolicy,
)
from gmm.online.action_gate import (  # noqa: E402
    PostActuationEvidenceGate,
    certify_projected_expected_cost_action,
    certify_waiting_debt_batched_action,
)
from orchestration.semantic.veto import (  # noqa: E402
    FirstSemanticVetoTreatment,
)
from gmm.online.pool import (  # noqa: E402
    ACTIVE,
    initialize_runtime_pool,
    read_runtime_pool,
)
from orchestration.semantic.phase_lease import (  # noqa: E402
    SemanticPhaseLease,
)
from orchestration.semantic.route_lease import (  # noqa: E402
    SemanticProtectedBudgetGuard,
    SemanticRouteEpochLease,
)
from orchestration.semantic.flow_guard import (  # noqa: E402
    LAST_COMMITTED_PLACEMENT,
    LATEST_NONZERO_SEMANTIC_TRANSITION,
    SemanticFlowGuard,
)
from orchestration.semantic.backpressure import (  # noqa: E402
    CONTINUATION_ALTERNATIVE_INTERVAL,
    MATERIALIZED_REMAINING_ROUTE,
    ROUTE_EDGE_ONLY,
    SemanticBackpressureQuoteUnavailable,
    apply_semantic_backpressure_admission,
)
from orchestration.semantic.pressure_probe import (  # noqa: E402
    MaterializedPressureProbe,
    MaterializedPressureProbeError,
    MaterializedPressureProbeGate,
    budget_transport_bytes,
    build_probe_shadow,
    choose_materialized_pressure_probe,
    public_backlog_signal,
    public_candidate_budget_vectors,
)
from orchestration.online_quote_controller import (  # noqa: E402
    _load_program_may_call_effects,
    runtime_incumbent_candidate_id,
)
from orchestration.semantic.censored_donor import (  # noqa: E402
    apply_censored_donor_admission,
)
from orchestration.semantic.loan import (  # noqa: E402
    SemanticLoanLedger,
    SemanticLoanLedgerError,
)
from orchestration.semantic.loan_admission import (  # noqa: E402
    apply_semantic_loan_admission,
)
from orchestration.semantic.may_call_probe import (  # noqa: E402
    UnrealizedMayCallProbeLease,
)
from cmm.route_priority import (  # noqa: E402
    ROBUST_DESCENT,
)
from orchestration.semantic.bounded_authorization import (  # noqa: E402
    authorize_bounded_semantic_action,
)


_ONLINE_SNAPSHOT_DECISIONS = 4
from orchestration.semantic.direction import (  # noqa: E402
    authorize_latest_semantic_direction,
)
from gmm.online.projection import (  # noqa: E402
    ProjectedTransactionError,
    compile_projected_budget_transaction,
)
from orchestration.semantic.target_projection import (  # noqa: E402
    ExactTargetProjectionError,
    project_desired_target,
)
from ams.beacon import (  # noqa: E402
    read_semantic_generation,
)


class OnlineBudgetControllerError(RuntimeError):
    pass


def _cost_surface_is_uncertain_at_incumbent(
    expected_cost_shadow: Mapping[str, Any],
) -> bool:
    """Return whether OS sees a better direction but cannot authorize it.

    This is the exact state that would otherwise be projected onto repeated
    minimum-byte probes.  A closed global target, a service-feasibility
    recovery, or an incumbent optimum does not enter the batched pressure
    path.
    """

    allocation = expected_cost_shadow.get("ours_os")
    if not isinstance(allocation, Mapping):
        return False
    incumbent = str(allocation.get("current_candidate_id") or "")
    preferred = str(allocation.get("preferred_candidate_id") or "")
    authorized = str(allocation.get("authorized_candidate_id") or "")
    return bool(
        incumbent
        and preferred
        and preferred != incumbent
        and authorized == incumbent
        and allocation.get("status") != "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
    )


def _closed_joint_candidate_improvement_seconds(
    expected_cost_shadow: Mapping[str, Any], *, candidate_id: str
) -> float:
    """Return the candidate's conservative closed OS/Full point gain.

    A semantic recovery certificate ranks candidates but does not manufacture
    time.  Actuation still needs a benefit in the controller's objective unit
    (seconds) that can amortize switching.  Missing, non-finite, or
    non-improving score pairs therefore close to zero rather than inheriting a
    synthetic epsilon.
    """

    gains: list[float] = []
    incumbent: str | None = None
    for arm_key in ("ours_os", "ours_full"):
        allocation = expected_cost_shadow.get(arm_key)
        if not isinstance(allocation, Mapping):
            return 0.0
        current = str(allocation.get("current_candidate_id") or "")
        if not current or (incumbent is not None and current != incumbent):
            return 0.0
        incumbent = current
        scores = {
            str(row.get("candidate_id") or ""): row
            for row in allocation.get("scores") or ()
            if isinstance(row, Mapping) and row.get("admitted") is True
        }
        if current not in scores or candidate_id not in scores:
            return 0.0
        try:
            current_cost = float(scores[current]["expected_total_seconds"])
            candidate_cost = float(
                scores[candidate_id]["expected_total_seconds"]
            )
        except (KeyError, TypeError, ValueError):
            return 0.0
        if not math.isfinite(current_cost) or not math.isfinite(candidate_cost):
            return 0.0
        gains.append(current_cost - candidate_cost)
    return max(0.0, min(gains, default=0.0))


def _public_minimum_service_budgets(
    expected_cost_shadow: Mapping[str, Any],
    *,
    arm: str,
    baseline: Mapping[str, int],
) -> dict[str, int]:
    """Merge opaque CMM service floors across the current public surface."""

    result = {str(component): int(value) for component, value in baseline.items()}
    by_candidate = (
        (expected_cost_shadow.get("component_quotes") or {}).get(arm, {})
        if isinstance(expected_cost_shadow, Mapping)
        else {}
    )
    if not isinstance(by_candidate, Mapping):
        return result
    for quotes in by_candidate.values():
        if not isinstance(quotes, Mapping):
            continue
        for component, quote in quotes.items():
            if not isinstance(quote, Mapping):
                continue
            try:
                floor = int(quote.get("minimum_service_budget_bytes") or 0)
            except (TypeError, ValueError):
                continue
            result[str(component)] = max(
                int(result.get(str(component), 0)), floor
            )
    return result


def _certified_recovery_debt_reduction_seconds(
    recovery_override: Mapping[str, Any] | None,
) -> float:
    """Read a public, seconds-valued recovery benefit certificate.

    The CMM has already lowered component-private residency into an opaque
    expected recovery debt.  A positive reduction is therefore objective
    time, not synthetic PL credit.  Malformed, non-finite, and negative
    values fail closed to zero.
    """

    certificate = (
        recovery_override.get("certificate")
        if isinstance(recovery_override, Mapping)
        else None
    )
    reductions = (
        certificate.get("target_reductions")
        if isinstance(certificate, Mapping)
        else None
    )
    if not isinstance(reductions, Sequence) or isinstance(
        reductions, (str, bytes)
    ):
        return 0.0
    values = []
    for row in reductions:
        if not isinstance(row, Mapping):
            continue
        try:
            value = float(row.get("recovery_reduction_seconds", 0.0))
        except (TypeError, ValueError):
            continue
        if math.isfinite(value) and value > 0.0:
            values.append(value)
    return max(values, default=0.0)


def _arm_candidate_improvement_seconds(
    expected_cost_shadow: Mapping[str, Any],
    *,
    arm: str,
    candidate_id: str,
) -> float:
    """Read one arm's point improvement from the public quote surface."""

    key = {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}.get(str(arm))
    allocation = expected_cost_shadow.get(key) if key is not None else None
    if not isinstance(allocation, Mapping):
        return 0.0
    incumbent = str(allocation.get("current_candidate_id") or "")
    scores = {
        str(row.get("candidate_id") or ""): row
        for row in allocation.get("scores") or ()
        if isinstance(row, Mapping) and row.get("admitted") is True
    }
    if not incumbent or incumbent not in scores or candidate_id not in scores:
        return 0.0
    try:
        current = float(scores[incumbent]["expected_total_seconds"])
        target = float(scores[candidate_id]["expected_total_seconds"])
    except (
        KeyError,
        TypeError,
        ValueError,
        MaterializedPressureProbeError,
        OnlineBudgetControllerError,
    ):
        return 0.0
    if not math.isfinite(current) or not math.isfinite(target):
        return 0.0
    return max(0.0, current - target)


def _candidate_budget_direction(
    expected_cost_shadow: Mapping[str, Any], *, candidate_id: str
) -> tuple[tuple[str, int], ...] | None:
    """Return a component-opaque signed byte-flow direction for a target.

    Recovery persistence must survive a change in the exact feasible lattice
    endpoint (for example, parentward_q4 to parentward_q8).  The public quote
    already exposes source and target bytes, so no native component state is
    required to identify that both candidates express the same control intent.
    """

    quotes_by_arm = expected_cost_shadow.get("component_quotes")
    if not isinstance(quotes_by_arm, Mapping):
        return None
    for arm in ("OURS_FULL", "OURS_OS"):
        arm_quotes = quotes_by_arm.get(arm)
        if not isinstance(arm_quotes, Mapping):
            continue
        candidate_quotes = arm_quotes.get(candidate_id)
        if not isinstance(candidate_quotes, Mapping):
            continue
        direction: list[tuple[str, int]] = []
        try:
            for component, quote in sorted(candidate_quotes.items()):
                if not isinstance(quote, Mapping):
                    return None
                source = int(quote["source_budget_bytes"])
                target = int(quote["target_budget_bytes"])
                direction.append(
                    (str(component), (target > source) - (target < source))
                )
        except (KeyError, TypeError, ValueError):
            return None
        return tuple(direction)
    return None


def _authorize_materialized_pressure_decision(
    decision: RecedingExpectedCostDecision,
    *,
    probe: MaterializedPressureProbe,
    stable_probe_cuts: int,
    required_stable_cuts: int,
    minimum_dwell_seconds: float,
    backpressure_admission: Mapping[str, Any] | None,
) -> tuple[RecedingExpectedCostDecision, Mapping[str, Any]]:
    """Carry a persistent public pressure response through the PL filters.

    ``build_probe_shadow`` deliberately labels its three-second objective gap
    as adaptive-control credit rather than a measured latency improvement.
    The ordinary OS/Full Pareto selector can still collapse that synthetic
    two-point cut back to the incumbent when a separate option-readiness
    surface decreases, even after the route/backpressure admission layer has
    explicitly retained the target.  That left a materialized queue waiting
    forever with an identical, authorized probe on every cut.

    This override is narrow: the public queue direction and the materialized
    PL pressure must agree, the post-admission target must remain admitted,
    the pressure direction must persist, and dwell must pass.  Fresh semantic
    identity, CMM state binding, flow guards, and the physical transaction are
    still checked by the unchanged downstream path.
    """

    target = probe.target_candidate_id
    projections = (
        backpressure_admission.get("candidate_projections") or ()
        if isinstance(backpressure_admission, Mapping)
        else ()
    )


    projection = next(
        (
            row
            for row in projections
            if isinstance(row, Mapping)
            and str(row.get("candidate_id") or "") == target
        ),
        None,
    )
    admission_retained = bool(
        target
        and isinstance(backpressure_admission, Mapping)
        and str(
            backpressure_admission.get("preferred_candidate_id_after_admission")
            or ""
        )
        == target
        and isinstance(projection, Mapping)
        and projection.get("admitted") is True
    )
    incumbent_matches = bool(
        target
        and target != probe.current_candidate_id
        and decision.incumbent_candidate_id == probe.current_candidate_id
    )
    pressure_certificate = bool(
        probe.queue_direction_guard
        and math.isfinite(float(probe.alignment))
        and float(probe.alignment) > 0.0
    )
    persistent = stable_probe_cuts >= required_stable_cuts
    dwell_ok = bool(
        decision.dwell_elapsed_seconds is None
        or decision.dwell_elapsed_seconds >= minimum_dwell_seconds
    )
    authorized = bool(
        incumbent_matches
        and pressure_certificate
        and admission_retained
        and persistent
        and dwell_ok
    )
    audit = {
        "schema_version": "ame.materialized-pressure-decision-override.v1",
        "target_candidate_id": target,
        "incumbent_matches": incumbent_matches,
        "queue_and_pl_pressure_aligned": pressure_certificate,
        "post_admission_target_retained": admission_retained,
        "stable_probe_cuts": stable_probe_cuts,
        "required_stable_cuts": required_stable_cuts,
        "dwell_ok": dwell_ok,
        "authorized": authorized,
        "credit_is_measured_os_improvement": False,
        "component_native_state_used": False,
        "component_type_used": False,
        "future_trace_suffix_used": False,
    }
    if not authorized:
        return decision, audit
    return (
        replace(
            decision,
            global_preferred_candidate_id=str(target),
            bounded_candidate_id=str(target),
            expected_improvement_seconds=max(
                float(decision.transition_mean_seconds),
                float(decision.transition_upper_seconds),
            ),
            uncertain_probe_amortized=True,
            switching_cost_amortized=True,
            stable_cut_count=max(
                int(decision.stable_cut_count), int(stable_probe_cuts)
            ),
            semantic_veto=False,
            confidence_status="SEMANTIC_MATERIALIZED_PRESSURE_RESPONSE",
            semantic_direction=probe.direction_vector,
            semantic_direction_stable_cut_count=max(
                int(decision.semantic_direction_stable_cut_count),
                int(stable_probe_cuts),
            ),
            semantic_direction_certificate_used=True,
            status="RECEDING_SWITCH_AUTHORIZED",
        ),
        audit,
    )


_PL_ONLY_ACTION_CONFIDENCE = frozenset(
    {
        "SEMANTIC_OPTION_LEXICOGRAPHIC_TARGET",
        "ROBUST_SEMANTIC_BOUNDED_PROBE",
        "ROBUST_SEMANTIC_COUNTERDIRECTION_JOINT_DESCENT",
    }
)

_SEMANTIC_EPISODE_BOUNDED_CONFIDENCE = (
    _PL_ONLY_ACTION_CONFIDENCE | {"SEMANTIC_RECOVERY_COST_AMORTIZED"}
)


def _is_directional_subtarget(
    current: Mapping[str, int],
    desired: Mapping[str, int],
    candidate: Mapping[str, int],
) -> bool:
    """Return whether ``candidate`` lies on the public byte path to ``desired``."""

    if set(current) != set(desired) or set(current) != set(candidate):
        return False
    moved = False
    for component in current:
        desired_delta = int(desired[component]) - int(current[component])
        candidate_delta = int(candidate[component]) - int(current[component])
        if desired_delta == 0:
            if candidate_delta != 0:
                return False
            continue
        if candidate_delta == 0:
            continue
        if (candidate_delta > 0) != (desired_delta > 0):
            return False
        if abs(candidate_delta) > abs(desired_delta):
            return False
        moved = True
    return moved


def _project_recovery_override_to_semantic_episode(
    recovery_override: Mapping[str, Any] | None,
    *,
    gate: MaterializedPressureProbeGate | None,
    expected_cost_shadow: Mapping[str, Any],
    backpressure_admission: Mapping[str, Any] | None,
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any] | None]:
    """Project a recovery target into the shared component-opaque byte envelope.

    Recovery debt supplies a seconds-valued objective, not permission to jump
    across the receding controller's movement envelope.  When the best public
    recovery point is outside that envelope, choose the best admitted recovery
    point on the same byte path.  Candidate recovery certificates remain the
    only benefit input; component type and native state are never inspected.
    """

    if not isinstance(recovery_override, Mapping) or gate is None:
        return recovery_override, None
    desired_id = str(recovery_override.get("candidate_id") or "")
    if not desired_id:
        return recovery_override, None
    try:
        vectors = public_candidate_budget_vectors(expected_cost_shadow)
        allocation = expected_cost_shadow.get("ours_full") or {}
        current_id = str(allocation.get("current_candidate_id") or "")
        current = vectors[current_id]
        desired = vectors[desired_id]
    except (KeyError, TypeError, ValueError):
        return None, {
            "schema_version": "ame.semantic-episode-recovery-projection.v1",
            "status": "PUBLIC_RECOVERY_VECTOR_UNAVAILABLE",
            "desired_candidate_id": desired_id,
            "component_native_state_used": False,
            "component_type_used": False,
        }

    desired_direction = _byte_direction(current, desired)
    desired_movement = budget_transport_bytes(current, desired)
    if gate.admits_directional_movement(
        direction=desired_direction,
        movement_bytes=desired_movement,
    ):
        return recovery_override, {
            "schema_version": "ame.semantic-episode-recovery-projection.v1",
            "status": "DESIRED_RECOVERY_TARGET_WITHIN_ENVELOPE",
            "desired_candidate_id": desired_id,
            "projected_candidate_id": desired_id,
            "desired_movement_bytes": desired_movement,
            "projected_movement_bytes": desired_movement,
            "component_native_state_used": False,
            "component_type_used": False,
        }

    projections = (
        backpressure_admission.get("candidate_projections") or ()
        if isinstance(backpressure_admission, Mapping)
        else ()
    )
    bounded: list[tuple[float, int, str, Mapping[str, Any]]] = []
    for projection in projections:
        if (
            not isinstance(projection, Mapping)
            or projection.get("admitted") is not True
        ):
            continue
        candidate_id = str(projection.get("candidate_id") or "")
        certificate = projection.get("semantic_recovery_objective_override")
        if (
            not candidate_id
            or not isinstance(certificate, Mapping)
            or certificate.get("applied") is not True
            or candidate_id not in vectors
        ):
            continue
        candidate = vectors[candidate_id]
        if not _is_directional_subtarget(current, desired, candidate):
            continue
        movement = budget_transport_bytes(current, candidate)
        direction = _byte_direction(current, candidate)
        if not gate.admits_directional_movement(
            direction=direction,
            movement_bytes=movement,
        ):
            continue
        reduction = _certified_recovery_debt_reduction_seconds(
            {"certificate": certificate}
        )
        bounded.append((reduction, movement, candidate_id, certificate))

    if not bounded:
        return None, {
            "schema_version": "ame.semantic-episode-recovery-projection.v1",
            "status": "NO_RECOVERY_TARGET_WITHIN_ENVELOPE",
            "desired_candidate_id": desired_id,
            "desired_movement_bytes": desired_movement,
            "component_native_state_used": False,
            "component_type_used": False,
        }
    best_reduction = max(row[0] for row in bounded)
    tied = [row for row in bounded if math.isclose(row[0], best_reduction)]
    reduction, movement, candidate_id, certificate = min(
        tied, key=lambda row: (row[1], row[2])
    )
    return (
        {"candidate_id": candidate_id, "certificate": certificate},
        {
            "schema_version": "ame.semantic-episode-recovery-projection.v1",
            "status": "RECOVERY_TARGET_PROJECTED_TO_ENVELOPE",
            "desired_candidate_id": desired_id,
            "projected_candidate_id": candidate_id,
            "desired_movement_bytes": desired_movement,
            "projected_movement_bytes": movement,
            "projected_recovery_reduction_seconds": reduction,
            "component_native_state_used": False,
            "component_type_used": False,
        },
    )


def _gate_pl_only_action_on_materialized_backlog(
    decision: RecedingExpectedCostDecision,
    *,
    expected_cost_shadow: Mapping[str, Any],
    serving_info: Mapping[str, Any] | None,
    component_ids: tuple[str, ...],
    minimum_pending_imbalance: float,
    materialized_pressure_response: bool,
) -> tuple[RecedingExpectedCostDecision, Mapping[str, Any] | None]:
    """Do not let a latent PL option turn an uncertain OS hold into churn.

    PL supplies a structural partial order over OS-safe candidates.  It is not
    a second noisy throughput oracle.  A PL-only confidence class may break an
    uncertain OS incumbent only after service pressure is materialized at a
    receiver in the same public byte direction.  Explicit pressure responses
    and service-feasibility recovery already have stronger authorization and
    bypass this gate.
    """

    target = decision.action_candidate_id
    pl_only = decision.confidence_status in _PL_ONLY_ACTION_CONFIDENCE
    if (
        target is None
        or not pl_only
        or materialized_pressure_response
        or decision.service_feasibility_recovery
    ):
        return decision, None
    try:
        vectors = public_candidate_budget_vectors(expected_cost_shadow)
        current = vectors[decision.incumbent_candidate_id]
        signal = public_backlog_signal(
            serving_info,
            component_ids=component_ids,
            minimum_pending_imbalance=minimum_pending_imbalance,
            current_budget_bytes=current,
        )
        target_vector = vectors[target]
        receiver_ids = tuple(
            sorted(
                component
                for component in component_ids
                if int(target_vector[component]) > int(current[component])
            )
        )
        direction_aligned = bool(
            receiver_ids
            and signal.active
            and set(receiver_ids).issubset(signal.receiver_component_ids)
        )
        error = None
    except (KeyError, MaterializedPressureProbeError, TypeError, ValueError) as exc:
        signal = None
        receiver_ids = ()
        direction_aligned = False
        error = f"{type(exc).__name__}: {exc}"
    audit = {
        "schema_version": "ame.pl-only-materialized-backlog-gate.v1",
        "confidence_status": decision.confidence_status,
        "target_candidate_id": target,
        "receiver_component_ids": list(receiver_ids),
        "public_backlog_signal": (
            None if signal is None else signal.to_mapping()
        ),
        "direction_aligned": direction_aligned,
        "authorized": direction_aligned,
        "error": error,
        "policy": "PL_RANKS_OS_SAFE_SET_AND_BREAKS_UNCERTAINTY_ONLY_ON_MATERIALIZED_BACKLOG",
        "component_native_state_used": False,
        "component_type_used": False,
        "future_trace_suffix_used": False,
    }
    if direction_aligned:
        return decision, audit
    return (
        replace(
            decision,
            stable_cut_count=0,
            semantic_direction_certificate_used=False,
            status="RECEDING_HOLD",
        ),
        audit,
    )


def _compile_revalidated_binding(**kwargs: Any) -> tuple[Any | None, str | None]:
    """Treat a freshly rejected CMM target as an ordinary optimistic conflict."""

    try:
        return compile_projected_budget_transaction(**kwargs), None
    except (BudgetTransactionError, ProjectedTransactionError) as exc:
        return None, str(exc)


def _maximal_reclaimable_projection(
    *,
    desired_target_id: str,
    current_budgets: Mapping[str, int],
    desired_budgets: Mapping[str, int],
    allocation_unit_bytes: Mapping[str, int],
    pool_budget_bytes: int,
    stamps: Mapping[str, Mapping[str, Any]],
) -> tuple[Mapping[str, Any] | None, Mapping[str, Any]]:
    """Downshift an infeasible large move using only an opaque CMM envelope.

    The global policy still chooses a byte direction and desired vector.  A
    component may report that only a prefix of the requested donor release is
    currently reclaimable.  This transaction-boundary helper converts that
    closed public envelope into the farthest pool-conserving vector on the
    same direction.  The returned target is proposal-only and must receive a
    fresh target-specific exact CMM stamp before compilation.
    """

    current = {str(k): int(v) for k, v in current_budgets.items()}
    desired = {str(k): int(v) for k, v in desired_budgets.items()}
    donors = [name for name in current if desired.get(name, 0) < current[name]]
    if len(donors) != 1:
        return None, {
            "status": "PROJECTION_REQUIRES_ONE_DONOR",
            "desired_target_id": desired_target_id,
            "component_native_state_exposed": False,
        }
    donor = donors[0]
    capture = stamps.get(donor)
    if not isinstance(capture, Mapping):
        return None, {
            "status": "DONOR_STAMP_UNAVAILABLE",
            "desired_target_id": desired_target_id,
            "component_native_state_exposed": False,
        }
    nested_stamp = capture.get("state_stamp")
    stamp = nested_stamp if isinstance(nested_stamp, Mapping) else capture
    matches = [
        row
        for row in (stamp.get("candidate_shrink_previews") or ())
        if isinstance(row, Mapping)
        and int(row.get("target_budget_bytes", -1)) == desired[donor]
    ]
    projectable_statuses = {
        "INSUFFICIENT_EVICTABLE_ONLY",
        "NO_COMPLETE_EVICTABLE_PLAN",
        "ADMISSION_UNSAFE",
    }
    if len(matches) != 1 or str(matches[0].get("status") or "") not in (
        projectable_statuses
    ):
        return None, {
            "status": "DESIRED_TARGET_NOT_PARTIALLY_RECLAIMABLE",
            "desired_target_id": desired_target_id,
            "preview_status": (
                None if len(matches) != 1 else matches[0].get("status")
            ),
            "component_native_state_exposed": False,
        }
    try:
        projection = project_desired_target(
            desired_target_id=desired_target_id,
            current_budgets=current,
            desired_budgets=desired,
            allocation_unit_bytes=allocation_unit_bytes,
            pool_budget_bytes=int(pool_budget_bytes),
            current_reserve_bytes=int(pool_budget_bytes) - sum(current.values()),
            desired_donor_preview=matches[0],
        )
    except ExactTargetProjectionError as exc:
        return None, {
            "status": "RECLAIM_ENVELOPE_PROJECTION_FAILED",
            "desired_target_id": desired_target_id,
            "error": str(exc),
            "component_native_state_exposed": False,
        }
    candidates = projection.get("candidates") or ()
    maximal = candidates[-1].to_mapping() if candidates else None
    return maximal, {
        "status": (
            "MAXIMAL_RECLAIMABLE_TARGET_PROPOSED"
            if maximal is not None
            else "NO_POSITIVE_RECLAIMABLE_TARGET"
        ),
        "desired_target_id": desired_target_id,
        "desired_target_budgets": desired,
        "reclaim_envelope_status": projection.get("reclaim_envelope_status"),
        "reported_reclaim_bound_units": projection.get(
            "reported_reclaim_bound_units"
        ),
        "maximal_candidate": maximal,
        "target_specific_cmm_revalidation_required": True,
        "component_native_state_exposed": False,
    }


def _byte_direction(
    current: Mapping[str, int], target: Mapping[str, int]
) -> tuple[tuple[str, int], ...]:
    if set(current) != set(target) or not current:
        raise OnlineBudgetControllerError("byte direction domains differ")
    return tuple(
        (
            component,
            (int(target[component]) > int(current[component]))
            - (int(target[component]) < int(current[component])),
        )
        for component in sorted(current)
    )


def _service_breakpoint_search_feedback(
    *,
    gate: MaterializedPressureProbeGate,
    current_budget_bytes: Mapping[str, int],
    target_budget_bytes: Mapping[str, int],
    projection_limited: bool,
) -> Mapping[str, Any]:
    """Update geometric search only when its radius bounded the target."""

    before = gate.to_mapping()
    expanded = (
        False
        if projection_limited
        else gate.expand_after_service_breakpoint_miss(
            direction=_byte_direction(
                current_budget_bytes, target_budget_bytes
            )
        )
    )
    return {
        "schema_version": "ame.service-breakpoint-search.v1",
        "expanded": expanded,
        "feedback": (
            "WAITING_FOR_DONOR_RECLAIM_ENVELOPE"
            if projection_limited
            else "COMPLETE_RADIUS_MISSED_BREAKPOINT"
        ),
        "episode_before": before,
        "episode_after": gate.to_mapping(),
        "component_native_state_used": False,
        "component_type_used": False,
        "side_effects": False,
    }


def _project_semantic_episode_movement(
    decision: RecedingExpectedCostDecision,
    *,
    gate: MaterializedPressureProbeGate | None,
    current_budget_bytes: Mapping[str, int],
    target_budget_bytes: Mapping[str, int],
    materialized_pressure_response: bool,
) -> Mapping[str, Any] | None:
    """Share one byte trust region across independently authorized semantics."""

    if (
        gate is None
        or materialized_pressure_response
        or decision.service_feasibility_recovery
        or decision.confidence_status not in _SEMANTIC_EPISODE_BOUNDED_CONFIDENCE
    ):
        return None
    direction = _byte_direction(current_budget_bytes, target_budget_bytes)
    movement_bytes = budget_transport_bytes(
        current_budget_bytes,
        target_budget_bytes,
    )
    admitted = gate.admits_directional_movement(
        direction=direction,
        movement_bytes=movement_bytes,
    )
    return {
        "schema_version": "ame.semantic-episode-movement.v1",
        "confidence_status": decision.confidence_status,
        "direction": [
            {"component_id": component, "sign": sign}
            for component, sign in direction
        ],
        "movement_bytes": movement_bytes,
        "admitted": admitted,
        "episode_before_action": gate.to_mapping(),
        "component_native_state_used": False,
        "component_type_used": False,
        "future_trace_suffix_used": False,
    }


def _authorize_semantic_byte_move(
    identity: Mapping[str, Any],
    latest_epoch: Any | None,
    generation_beacon: int | None,
    *,
    evidence_monotonic_ns: int,
    now_monotonic_ns: int,
    stable_cut_count: int,
    required_stable_cuts: int,
    maximum_lease_seconds: float,
    semantic_veto: bool,
    current_budget_bytes: Mapping[str, int],
    target_budget_bytes: Mapping[str, int],
) -> tuple[bool, Mapping[str, Any], int]:
    """Use the source cut, or renew only from aligned latest public semantics."""

    direction = _byte_direction(current_budget_bytes, target_budget_bytes)
    source = authorize_bounded_semantic_action(
        identity,
        latest_epoch,
        generation_beacon,
        evidence_monotonic_ns=evidence_monotonic_ns,
        now_monotonic_ns=now_monotonic_ns,
        stable_cut_count=stable_cut_count,
        required_stable_cuts=required_stable_cuts,
        maximum_lease_seconds=maximum_lease_seconds,
        semantic_veto=semantic_veto,
        byte_direction=direction,
    )
    # A persistent lease from the bounded authorizer proves only monotone
    # identity, persistence, and age.  It deliberately does not know the
    # current pressure vector.  Therefore every non-exact lease must pass the
    # latest public-direction certificate below; otherwise an old childward
    # lease could authorize a move after the workload has turned parentward.
    if source.allowed and source.mode == "EXACT_EPOCH":
        return (
            True,
            {
                "schema_version": "ame.semantic-byte-move-authorization.v2",
                "allowed": True,
                "effective_mode": source.mode,
                "source_epoch_authorization": source.to_mapping(),
                "latest_direction_revalidation": None,
            },
            int(identity["generation"]),
        )

    renewal = authorize_latest_semantic_direction(
        identity,
        latest_epoch,
        generation_beacon,
        current_budget_bytes=current_budget_bytes,
        target_budget_bytes=target_budget_bytes,
        now_monotonic_ns=now_monotonic_ns,
        maximum_cut_age_seconds=maximum_lease_seconds,
        stable_cut_count=stable_cut_count,
        required_stable_cuts=required_stable_cuts,
        semantic_veto=semantic_veto,
    )
    generation = (
        int(renewal.authorized_generation)
        if renewal.authorized_generation is not None
        else int(identity["generation"])
    )
    return (
        renewal.allowed,
        {
            "schema_version": "ame.semantic-byte-move-authorization.v2",
            "allowed": renewal.allowed,
            "effective_mode": renewal.mode,
            "source_epoch_authorization": source.to_mapping(),
            "latest_direction_revalidation": renewal.to_mapping(),
        },
        generation,
    )


def _workload_terminal(path: Path | None) -> tuple[str, bool] | None:
    if path is None or not path.is_file():
        return None
    try:
        result = json.loads(path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return None
    return (
        ("WORKLOAD_COMPLETED", True)
        if result.get("valid") is True
        else ("WORKLOAD_FAILED", False)
    )


def _is_safe_pre_actuation_rejection(terminal: Mapping[str, Any]) -> bool:
    """True only when no component command was issued and the pool rolled back."""

    component = terminal.get("component_terminal") or {}
    resolved = terminal.get("resolved_pool_state") or {}
    return bool(
        component.get("terminal_status") == "PRE_ACTUATION_FAILED"
        and int(component.get("budget_command_count", -1)) == 0
        and resolved.get("status") == ACTIVE
    )


def _incumbent_publicly_service_safe(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> bool:
    """Use only closed public quotes to decide whether a lease may hold."""

    arm_key = {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}.get(arm)
    allocation = expected_cost_shadow.get(arm_key or "")
    quote_arms = expected_cost_shadow.get("component_quotes")
    quotes = quote_arms.get(arm) if isinstance(quote_arms, Mapping) else None
    if not isinstance(allocation, Mapping) or not isinstance(quotes, Mapping):
        return False
    incumbent = str(allocation.get("current_candidate_id") or "")
    component_quotes = quotes.get(incumbent)
    if not incumbent or not isinstance(component_quotes, Mapping):
        return False
    return bool(component_quotes) and all(
        isinstance(quote, Mapping)
        and quote.get("available") is True
        and quote.get("feasible") is True
        for quote in component_quotes.values()
    )


def _service_feasibility_recovery_required(
    expected_cost_shadow: Mapping[str, Any],
) -> bool:
    """Read the component-neutral liveness invariant from the OS quote arm."""

    allocation = expected_cost_shadow.get("ours_os")
    return bool(
        isinstance(allocation, Mapping)
        and allocation.get("status")
        == "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
    )


def _incumbent_public_budget_vector(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> Mapping[str, int]:
    """Read a no-op incumbent vector without treating it as an action."""

    arm_key = {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}.get(arm)
    allocation = expected_cost_shadow.get(arm_key or "")
    quote_arms = expected_cost_shadow.get("component_quotes")
    quotes = quote_arms.get(arm) if isinstance(quote_arms, Mapping) else None
    if not isinstance(allocation, Mapping) or not isinstance(quotes, Mapping):
        raise OnlineBudgetControllerError("incumbent public quote surface is absent")
    incumbent = str(allocation.get("current_candidate_id") or "")
    component_quotes = quotes.get(incumbent)
    if not incumbent or not isinstance(component_quotes, Mapping):
        raise OnlineBudgetControllerError("incumbent public quote is absent")
    result = {}
    for component, quote in component_quotes.items():
        if not isinstance(quote, Mapping):
            raise OnlineBudgetControllerError("incumbent component quote is malformed")
        source = int(quote.get("source_budget_bytes") or 0)
        target = int(quote.get("target_budget_bytes") or 0)
        if source <= 0 or source != target:
            raise OnlineBudgetControllerError("incumbent quote is not a byte no-op")
        result[str(component)] = source
    if not result:
        raise OnlineBudgetControllerError("incumbent budget vector is empty")
    return result


def _candidate_reserve_bytes(
    expected_cost_shadow: Mapping[str, Any], candidate_id: str
) -> int:
    """Read the global reserve attached to a public candidate quote.

    Component quotes intentionally expose only component budgets.  Reserve is
    nevertheless part of the root-pool conservation contract and must be
    supplied to policy guards that validate a candidate move.
    """

    accounting = expected_cost_shadow.get("candidate_pool_accounting")
    if not isinstance(accounting, Mapping):
        return 0
    row = accounting.get(candidate_id)
    if not isinstance(row, Mapping):
        return 0
    try:
        reserve = int(row.get("reserve_bytes") or 0)
    except (TypeError, ValueError) as exc:
        raise OnlineBudgetControllerError(
            "candidate reserve bytes are malformed"
        ) from exc
    if reserve < 0:
        raise OnlineBudgetControllerError("candidate reserve bytes are negative")
    return reserve


def _preserve_materialized_probe_episode_across_hold(
    gate: MaterializedPressureProbeGate | None,
    *,
    tick: int,
    pressure_idle: bool = False,
) -> None:
    """Advance a non-action cut without refunding movement on mere gaps."""

    if gate is not None:
        gate.observe(
            tick=tick,
            direction=None,
            pressure_idle=pressure_idle,
        )


def _established_episode_pressure_continuation(
    gate: MaterializedPressureProbeGate | None,
    probe: MaterializedPressureProbe,
    backlog_signal: Any | None,
) -> bool:
    """Retain a PL-established direction across a semantically silent cut.

    PL establishes or reverses an episode; it is not required to restate the
    same fact on every concurrent runtime cut.  Once at least one move has
    committed, a CMM-advertised candidate may therefore continue the episode
    when the raw PL projection is *silent* (not opposing) and the public
    receiver/donor queues still match the established byte direction.  This
    is deliberately unavailable before the first PL-certified action and
    never converts a negative PL projection into queue-only authority.
    """

    if gate is None or gate.direction is None:
        return False
    if gate.committed_movement_bytes <= 0 or probe.direction != gate.direction:
        return False
    raw_alignment = (
        probe.alignment
        if probe.semantic_alignment is None
        else probe.semantic_alignment
    )
    if abs(float(raw_alignment)) > 1e-9:
        return False
    if (
        backlog_signal is None
        or not bool(getattr(backlog_signal, "active", False))
        or not probe.queue_direction_guard
    ):
        return False
    direction = dict(gate.direction)
    receivers = set(getattr(backlog_signal, "receiver_component_ids", ()) or ())
    donors = set(getattr(backlog_signal, "donor_component_ids", ()) or ())
    positive = {component for component, sign in direction.items() if sign > 0}
    negative = {component for component, sign in direction.items() if sign < 0}
    return bool(
        positive
        and negative
        and positive.issubset(receivers)
        and negative.issubset(donors)
    )


def _established_episode_floor_batching(
    gate: MaterializedPressureProbeGate | None,
    probe: MaterializedPressureProbe,
    backlog_signal: Any | None,
) -> bool:
    """Authorize one large floor-safe step after a PL episode is established.

    The first action in a direction stays conservative.  Subsequent cuts may
    batch the CMM candidate lattice only when the already-committed direction,
    non-opposing PL projection, and public receiver/donor queues still agree.
    The public backlog signal already requires a material receiver-over-donor
    imbalance; requiring an *absolutely empty* donor made batching depend on a
    transient zero and forced dozens of costly lattice-edge transactions under
    mixed load.  The CMM remains solely responsible for advertising feasible
    target vectors and its opaque admission floor.
    """

    if gate is None or gate.direction is None:
        return False
    if gate.committed_movement_bytes <= 0 or probe.direction != gate.direction:
        return False
    raw_alignment = (
        probe.alignment
        if probe.semantic_alignment is None
        else probe.semantic_alignment
    )
    if float(raw_alignment) < -1e-9:
        return False
    if (
        backlog_signal is None
        or not bool(getattr(backlog_signal, "active", False))
        or not probe.queue_direction_guard
    ):
        return False
    direction = dict(gate.direction)
    receivers = set(getattr(backlog_signal, "receiver_component_ids", ()) or ())
    donors = set(getattr(backlog_signal, "donor_component_ids", ()) or ())
    positive = {component for component, sign in direction.items() if sign > 0}
    negative = {component for component, sign in direction.items() if sign < 0}
    return bool(
        positive
        and negative
        and positive.issubset(receivers)
        and negative.issubset(donors)
    )


def _public_serving_progress_snapshot(
    serving_info: Mapping[str, Any] | None,
    component_ids: tuple[str, ...] | list[str],
) -> Mapping[str, Mapping[str, int]]:
    """Capture only component-neutral public progress counters.

    An exact CMM binding may be temporarily infeasible because a donor has
    live, non-reclaimable state.  GMM must not inspect why that state is
    pinned.  Completion and in-flight counts are enough to establish that the
    public serving state has progressed and an opaque exact binding can now
    have a different result.
    """

    rows = serving_info if isinstance(serving_info, Mapping) else {}
    return {
        str(component): {
            "completion_count": max(
                0,
                int(
                    ((rows.get(component) or {}).get("completion_count") or 0)
                ),
            ),
            "in_flight_count": max(
                0,
                int(
                    ((rows.get(component) or {}).get("in_flight_count") or 0)
                ),
            ),
        }
        for component in component_ids
    }


def _binding_progress_retry_audit(
    *,
    cached_failure: Mapping[str, Any],
    serving_info: Mapping[str, Any] | None,
    donor_component_ids: tuple[str, ...],
    age_seconds: float,
    minimum_progress_age_seconds: float,
    minimum_donor_completions: int,
) -> Mapping[str, Any]:
    """Decide whether public donor progress should re-arm exact binding.

    This is an event-conditioned rate limiter, not a model of component
    internals: retry requires both a minimum interval and newly completed
    donor requests.  A fully drained donor still re-arms immediately.  The
    ordinary maximum backoff remains a final liveness bound if counters are
    unavailable.
    """

    current = _public_serving_progress_snapshot(
        serving_info, list(donor_component_ids)
    )
    prior_raw = cached_failure.get("donor_serving_progress")
    prior = prior_raw if isinstance(prior_raw, Mapping) else {}
    completion_delta = 0
    for component in donor_component_ids:
        current_row = current.get(component) or {}
        prior_row_raw = prior.get(component)
        prior_row = prior_row_raw if isinstance(prior_row_raw, Mapping) else {}
        completion_delta += max(
            0,
            int(current_row.get("completion_count") or 0)
            - int(prior_row.get("completion_count") or 0),
        )
    donors_drained = bool(donor_component_ids) and all(
        int((current.get(component) or {}).get("in_flight_count") or 0) == 0
        for component in donor_component_ids
    )
    progressed = bool(
        donor_component_ids
        and age_seconds >= minimum_progress_age_seconds
        and completion_delta >= minimum_donor_completions
    )
    return {
        "rearm": donors_drained or progressed,
        "donors_drained": donors_drained,
        "progress_rearm": progressed,
        "age_seconds": max(0.0, float(age_seconds)),
        "minimum_progress_age_seconds": max(
            0.0, float(minimum_progress_age_seconds)
        ),
        "donor_completion_delta": completion_delta,
        "minimum_donor_completions": max(1, int(minimum_donor_completions)),
        "donor_component_ids": list(donor_component_ids),
        "component_native_state_used": False,
    }


def _public_component_resize_timings(
    journaled_terminal: Mapping[str, Any],
) -> list[Mapping[str, Any]]:
    """Project private transaction records into component-opaque timings."""

    component_terminal = journaled_terminal.get("component_terminal") or {}
    rows: list[Mapping[str, Any]] = []
    for record in component_terminal.get("component_terminals") or ():
        if not isinstance(record, Mapping):
            continue
        started_ns = record.get("started_at_monotonic_ns")
        finished_ns = record.get("finished_at_monotonic_ns")
        if not isinstance(started_ns, int) or not isinstance(finished_ns, int):
            continue
        source = int(record["source_budget_bytes"])
        target = int(record["target_budget_bytes"])
        terminal = record.get("terminal") or {}
        rows.append(
            {
                "schema_version": "gmm.component-budget-transition-timing.v1",
                "component_instance_id": str(record["component_id"]),
                "direction": "SHRINK" if target < source else "GROW",
                "phase": str(record["phase"]),
                "source_budget_bytes": source,
                "target_budget_bytes": target,
                "movement_bytes": abs(target - source),
                "started_at_monotonic_ns": started_ns,
                "finished_at_monotonic_ns": finished_ns,
                "wall_ns": finished_ns - started_ns,
                "wall_ms": (finished_ns - started_ns) / 1_000_000,
                "terminal_status": terminal.get("terminal_status"),
                "transition_feedback_status": record.get(
                    "transition_feedback_status"
                ),
                "component_native_state_exposed": False,
            }
        )
    return rows


def _timing_summary(
    rows: Sequence[Mapping[str, Any]],
    *,
    wall_key: str = "wall_ns",
) -> Mapping[str, Any]:
    values = [
        int(row[wall_key])
        for row in rows
        if isinstance(row.get(wall_key), int) and int(row[wall_key]) >= 0
    ]
    total = sum(values)
    return {
        "sample_count": len(values),
        "total_wall_ns": total,
        "mean_wall_ns": (total / len(values)) if values else None,
        "mean_wall_ms": (total / len(values) / 1_000_000) if values else None,
        "max_wall_ns": max(values) if values else None,
        "max_wall_ms": (max(values) / 1_000_000) if values else None,
    }


def control(
    *,
    contract_path: Path,
    mode: str,
    run_id: str,
    sidecar_output: Path,
    semantic_journal_path: Path,
    generation_beacon_path: Path,
    runtime_pool_journal_path: Path,
    output: Path,
    arm: str = "OURS_OS",
    semantic_event_treatment: str = "NONE",
    required_stable_cuts: int = 2,
    minimum_dwell_seconds: float = 10.0,
    transition_mean_seconds: float = 0.05,
    maximum_evidence_gap_seconds: float = 5.0,
    maximum_semantic_action_lease_seconds: float = 0.0,
    action_projection: str = DIRECT_FEASIBLE_GLOBAL_TARGET,
    full_action_rule: str = FULL_GLOBAL_MINIMIZER,
    semantic_phase_lease: bool = False,
    semantic_route_epoch_lease: bool = False,
    semantic_flow_guard: bool = False,
    semantic_flow_reference_policy: str = LAST_COMMITTED_PLACEMENT,
    semantic_flow_require_directional_evidence: bool = False,
    semantic_flow_minimum_transition_mass: float = 0.0,
    semantic_backpressure_admission: bool = False,
    semantic_backpressure_priority_model: str = ROUTE_EDGE_ONLY,
    minimum_component_budget_bytes: int = 8 * 1024**3,
    maximum_probe_actions_per_direction: int = 1,
    maximum_probe_movement_bytes: int | None = None,
    probe_rearm_after_idle_cuts: int | None = None,
    persistent_pressure_extension_after_cuts: int | None = None,
    persistent_pressure_extension_bytes: int | None = None,
    max_persistent_pressure_extensions_per_direction: int = 0,
    maximum_protected_shrink_fraction: float = 0.0,
    minimum_probe_active_root_count: int = 0,
    minimum_materialized_pending_imbalance: int = 4,
    semantic_program_effects_path: Path | None = None,
    censored_donor_protection: bool = False,
    diagnostic_semantic_loan_cap_bytes: int | None = None,
    maximum_actions: int | None = 2,
    workload_result_path: Path | None = None,
    timeout_s: float = 1800.0,
    poll_interval_s: float = 0.1,
    control_interval_seconds: float = 10.0,
    infeasible_binding_backoff_seconds: float = 30.0,
    infeasible_binding_progress_retry_seconds: float = 30.0,
    infeasible_binding_progress_retry_completions: int = 8,
    semantic_input_enabled: bool = True,
) -> Mapping[str, Any]:
    if arm not in {"OURS_OS", "OURS_FULL"}:
        raise ValueError("arm must be OURS_OS or OURS_FULL")
    if not semantic_input_enabled and (
        arm != "OURS_OS"
        or semantic_event_treatment != "NONE"
        or semantic_phase_lease
        or semantic_route_epoch_lease
        or semantic_flow_guard
        or semantic_backpressure_admission
        or semantic_program_effects_path is not None
    ):
        raise ValueError("OS-only control cannot consume AMS policy inputs")
    if not math.isfinite(float(control_interval_seconds)) or float(
        control_interval_seconds
    ) <= 0.0:
        raise ValueError("control interval must be finite and positive")
    if maximum_semantic_action_lease_seconds < 0:
        raise ValueError("maximum semantic action lease must be nonnegative")
    if infeasible_binding_backoff_seconds < 0:
        raise ValueError("infeasible binding backoff must be nonnegative")
    if infeasible_binding_progress_retry_seconds < 0:
        raise ValueError(
            "infeasible binding progress retry interval must be nonnegative"
        )
    if (
        not isinstance(infeasible_binding_progress_retry_completions, int)
        or isinstance(infeasible_binding_progress_retry_completions, bool)
        or infeasible_binding_progress_retry_completions <= 0
    ):
        raise ValueError(
            "infeasible binding progress retry completions must be a "
            "positive integer"
        )
    if (
        not isinstance(minimum_probe_active_root_count, int)
        or isinstance(minimum_probe_active_root_count, bool)
        or minimum_probe_active_root_count < 0
    ):
        raise ValueError("minimum probe active root count must be nonnegative integer")
    if (
        not isinstance(minimum_materialized_pending_imbalance, int)
        or isinstance(minimum_materialized_pending_imbalance, bool)
        or minimum_materialized_pending_imbalance <= 0
    ):
        raise ValueError(
            "minimum materialized pending imbalance must be a positive integer"
        )
    if semantic_event_treatment not in {"NONE", "TAKE", "HOLD"}:
        raise ValueError("semantic_event_treatment must be NONE, TAKE, or HOLD")
    if semantic_event_treatment != "NONE" and arm != "OURS_OS":
        raise ValueError("semantic event treatment requires the common OS arm")
    if semantic_phase_lease and arm != "OURS_FULL":
        raise ValueError("semantic phase lease requires the Full arm")
    if semantic_route_epoch_lease and (
        arm != "OURS_FULL" or not semantic_backpressure_admission
    ):
        raise ValueError(
            "semantic route-epoch lease requires Full backpressure admission"
        )
    if semantic_flow_guard and arm != "OURS_FULL":
        raise ValueError("semantic flow guard requires the Full arm")
    if semantic_backpressure_admission and arm != "OURS_FULL":
        raise ValueError("semantic backpressure admission requires the Full arm")
    if semantic_backpressure_priority_model not in {
        ROUTE_EDGE_ONLY,
        MATERIALIZED_REMAINING_ROUTE,
        CONTINUATION_ALTERNATIVE_INTERVAL,
    }:
        raise ValueError("unknown semantic backpressure priority model")
    if (
        semantic_backpressure_admission
        and semantic_backpressure_priority_model
        == CONTINUATION_ALTERNATIVE_INTERVAL
        and semantic_program_effects_path is None
    ):
        raise ValueError(
            "continuation-alternative priority requires program effects"
        )
    if diagnostic_semantic_loan_cap_bytes is not None:
        if arm != "OURS_FULL" or diagnostic_semantic_loan_cap_bytes <= 0:
            raise ValueError(
                "a positive diagnostic semantic-loan cap requires the Full arm"
            )
    if (
        not isinstance(maximum_probe_actions_per_direction, int)
        or isinstance(maximum_probe_actions_per_direction, bool)
        or maximum_probe_actions_per_direction <= 0
    ):
        raise ValueError("maximum probe actions per direction must be positive")
    if maximum_probe_movement_bytes is not None and (
        not isinstance(maximum_probe_movement_bytes, int)
        or isinstance(maximum_probe_movement_bytes, bool)
        or maximum_probe_movement_bytes <= 0
    ):
        raise ValueError("maximum probe movement must be positive when set")
    if probe_rearm_after_idle_cuts is not None and (
        not isinstance(probe_rearm_after_idle_cuts, int)
        or isinstance(probe_rearm_after_idle_cuts, bool)
        or probe_rearm_after_idle_cuts <= 0
    ):
        raise ValueError("probe rearm idle cuts must be positive when set")
    if not 0.0 <= maximum_protected_shrink_fraction <= 1.0:
        raise ValueError("maximum protected shrink fraction must be in [0, 1]")
    if maximum_actions is not None and maximum_actions <= 0:
        raise ValueError("maximum_actions must be positive")
    if maximum_actions is None and workload_result_path is None:
        raise ValueError("unbounded action mode requires a workload result path")
    contract = _load_contract(contract_path)
    program_may_call_effects = _load_program_may_call_effects(
        contract, semantic_program_effects_path
    )
    unrealized_may_call_probe_lease = (
        UnrealizedMayCallProbeLease(program_may_call_effects)
        if semantic_backpressure_admission
        and semantic_backpressure_priority_model
        == CONTINUATION_ALTERNATIVE_INTERVAL
        else None
    )
    components = experiment_components(contract, mode, run_id)
    attached_pool = (
        read_runtime_pool(runtime_pool_journal_path, require_active=True)
        if runtime_pool_journal_path.is_file()
        else None
    )
    pool_bytes = int(
        attached_pool.pool_budget_bytes
        if attached_pool is not None
        else contract["phase_0_initialization_calibration"]["fixed_total_bytes"]
    )
    component_bindings = tuple(
        KVCachedComponentBinding(
            component_id=str(item["component_id"]),
            ipc_name=str(item["ipc_name"]),
        )
        for _, item in sorted(components.items())
    )
    component_domain = {item.component_id for item in component_bindings}
    allocation_unit_bytes = {
        str(item["component_id"]): int(
            contract["budget_geometry"][role]["page_group_bytes"]
        )
        for role, item in components.items()
    }
    if (
        set(allocation_unit_bytes) != component_domain
        or any(value <= 0 for value in allocation_unit_bytes.values())
    ):
        raise ValueError("component allocation-unit geometry is incomplete")
    if (
        not isinstance(minimum_component_budget_bytes, int)
        or isinstance(minimum_component_budget_bytes, bool)
        or minimum_component_budget_bytes <= 0
    ):
        raise ValueError("minimum component budget must be positive integer bytes")
    minimum_budget_by_component = {
        component: int(minimum_component_budget_bytes)
        for component in component_domain
    }
    journal = (
        AppendOnlyOnlineSemanticEpochJournal(semantic_journal_path, run_id=run_id)
        if semantic_input_enabled
        else None
    )
    policy = RecedingExpectedCostPolicy(
        required_stable_cuts=required_stable_cuts,
        minimum_dwell_seconds=minimum_dwell_seconds,
        transition_mean_seconds=transition_mean_seconds,
        maximum_evidence_gap_seconds=maximum_evidence_gap_seconds,
        action_projection=action_projection,
        full_action_rule=full_action_rule,
    )
    materialized_probe_gate = (
        MaterializedPressureProbeGate(
            required_stable_cuts=required_stable_cuts,
            max_actions_per_direction=maximum_probe_actions_per_direction,
            max_movement_bytes_per_direction=maximum_probe_movement_bytes,
            rearm_after_idle_cuts=probe_rearm_after_idle_cuts,
            persistent_pressure_extension_after_cuts=(
                persistent_pressure_extension_after_cuts
            ),
            persistent_pressure_extension_bytes=(
                persistent_pressure_extension_bytes
            ),
            max_persistent_pressure_extensions_per_direction=(
                max_persistent_pressure_extensions_per_direction
            ),
        )
        if semantic_backpressure_admission and arm == "OURS_FULL"
        else None
    )
    # One component-neutral receding-horizon gate covers every byte action.
    # It prevents the controller from treating its own transient queue effect
    # as an independent workload phase; service-feasibility recovery remains
    # the sole bypass.
    post_actuation_evidence_gate = PostActuationEvidenceGate()
    event_treatment = (
        None
        if semantic_event_treatment == "NONE"
        else FirstSemanticVetoTreatment(treatment=semantic_event_treatment)
    )
    phase_lease = SemanticPhaseLease() if semantic_phase_lease else None
    route_epoch_lease = (
        SemanticRouteEpochLease() if semantic_route_epoch_lease else None
    )
    protected_budget_guard = (
        SemanticProtectedBudgetGuard(maximum_protected_shrink_fraction)
        if semantic_backpressure_admission
        and arm == "OURS_FULL"
        and maximum_protected_shrink_fraction > 0.0
        else None
    )
    flow_guard = (
        SemanticFlowGuard(
            reference_policy=semantic_flow_reference_policy,
            require_directional_evidence=(
                semantic_flow_require_directional_evidence
            ),
            minimum_directional_transition_mass=(
                semantic_flow_minimum_transition_mass
            ),
        )
        if semantic_flow_guard
        else None
    )
    loan_ledger = (
        SemanticLoanLedger()
        if diagnostic_semantic_loan_cap_bytes is not None
        else None
    )
    started_ns = time.monotonic_ns()
    deadline = time.monotonic() + timeout_s
    seen_ticks: set[int] = set()
    decisions: list[Mapping[str, Any]] = []
    gmm_decision_timings: list[Mapping[str, Any]] = []
    actions: list[Mapping[str, Any]] = []
    pre_actuation_rejections: list[Mapping[str, Any]] = []
    binding_infeasibility_cache: dict[
        tuple[tuple[tuple[str, int], ...], tuple[tuple[str, int], ...]],
        Mapping[str, Any],
    ] = {}
    binding_backoff_suppression_count = 0
    coalesced_historical_quote_count = 0
    recovery_override_direction: tuple[tuple[str, int], ...] | None = None
    recovery_override_stable_cuts = 0
    pending_reclaim_transition: dict[str, Any] | None = None
    active_gmm_decision_timing: dict[str, Any] | None = None

    def finish_gmm_decision_timing(
        decision_row: Mapping[str, Any] | None = None,
    ) -> None:
        """Close one pure allocation-computation interval.

        The interval starts after a closed public quote has been selected and
        ends when the allocator emits an allocation/HOLD decision.  CMM state
        binding, command publication, and physical convergence are outside
        this interval and are measured separately.
        """

        nonlocal active_gmm_decision_timing
        if active_gmm_decision_timing is None:
            return
        finished_ns = time.monotonic_ns()
        finished_cpu_ns = time.process_time_ns()
        row = decision_row
        if row is None:
            decision_index = int(
                active_gmm_decision_timing["decision_audit_start_index"]
            )
            if len(decisions) > decision_index:
                row = decisions[-1]
        gmm_decision_timings.append(
            {
                "schema_version": "gmm.allocation-decision-timing.v1",
                "tick": int(active_gmm_decision_timing["tick"]),
                "boundary": "CLOSED_PUBLIC_QUOTE_TO_ALLOCATION_DECISION",
                "started_at_monotonic_ns": int(
                    active_gmm_decision_timing["started_at_monotonic_ns"]
                ),
                "finished_at_monotonic_ns": finished_ns,
                "wall_ns": finished_ns
                - int(active_gmm_decision_timing["started_at_monotonic_ns"]),
                "wall_ms": (
                    finished_ns
                    - int(active_gmm_decision_timing["started_at_monotonic_ns"])
                )
                / 1_000_000,
                "cpu_ns": finished_cpu_ns
                - int(active_gmm_decision_timing["started_at_cpu_ns"]),
                "decision_status": None if row is None else row.get("status"),
                "action_candidate_id": (
                    None if row is None else row.get("action_candidate_id")
                ),
                "includes_cmm_binding": False,
                "includes_component_transition": False,
            }
        )
        active_gmm_decision_timing = None

    def report(*, status: str, valid: bool | None) -> Mapping[str, Any]:
        finish_gmm_decision_timing()
        resize_timings = [
            timing
            for action in actions
            for timing in action.get("component_resize_timings") or ()
        ]
        result = {
            "schema_version": "gmm.online-budget-actions.v1",
            "run_id": run_id,
            "mode": mode,
            "status": status,
            "valid": valid,
            "started_at_monotonic_ns": started_ns,
            "finished_at_monotonic_ns": time.monotonic_ns(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "arm": arm,
            "semantic_input": "AMS" if semantic_input_enabled else "NONE_OS_ONLY",
            "semantic_event_treatment": (
                {
                    "treatment": "NONE",
                    "triggered": False,
                    "episode_completed": False,
                    "native_component_state_visible": False,
                }
                if event_treatment is None
                else event_treatment.to_mapping()
            ),
            "required_stable_cuts": required_stable_cuts,
            "minimum_dwell_seconds": minimum_dwell_seconds,
            "control_interval_seconds": float(control_interval_seconds),
            "transition_mean_seconds": transition_mean_seconds,
            "maximum_evidence_gap_seconds": maximum_evidence_gap_seconds,
            "semantic_action_authorization": {
                "policy": (
                    "EXACT_EPOCH_OR_BOUNDED_PERSISTENT_AGGREGATE_DIRECTION"
                    if semantic_input_enabled
                    else "PHYSICAL_CUT_NO_AMS_INPUT"
                ),
                "maximum_lease_seconds": (
                    maximum_semantic_action_lease_seconds
                ),
                "physical_feasibility_revalidated_separately": True,
                "fresh_cmm_state_stamp_required": True,
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "action_projection": action_projection,
            "full_action_rule": full_action_rule,
            "semantic_phase_lease": {
                "enabled": semantic_phase_lease,
                "policy": "ONE_ACTION_PER_EXACT_SEMANTIC_PHASE_EPISODE",
                "service_safety_override": "CLOSED_PUBLIC_INCUMBENT_QUOTE",
                "future_trace_suffix_used": False,
                "component_native_state_used": False,
            },
            "semantic_route_epoch_lease": {
                "enabled": semantic_route_epoch_lease,
                "policy": "ONE_ACTION_PER_REMAINING_ROUTE_PRESSURE_SIGN_EPOCH",
                "regenerative_boundary": (
                    "SORTED_SIGN_VECTOR(MUST_RETURN_MASS/2-REALIZED_RETURN_MASS)"
                ),
                "service_safety_override": "CLOSED_PUBLIC_INCUMBENT_QUOTE",
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "semantic_flow_guard": {
                "enabled": semantic_flow_guard,
                "policy": "SEMANTIC_FLOW_ALIGNMENT_GUARD",
                "rule": (
                    "INNER_PRODUCT(DELTA_NORMALIZED_PROGRESS,DELTA_BUDGET)>=0"
                ),
                "reference": semantic_flow_reference_policy,
                "directional_evidence_required": (
                    semantic_flow_require_directional_evidence
                ),
                "minimum_directional_transition_mass": (
                    semantic_flow_minimum_transition_mass
                ),
                "transition_mass_unit": "ROOT",
                "service_safety_override": "CLOSED_PUBLIC_INCUMBENT_QUOTE",
                "future_trace_suffix_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
            },
            "semantic_backpressure_admission": {
                "enabled": semantic_backpressure_admission,
                "policy": "REMAINING_ROUTE_FILTER_THEN_REOPTIMIZE",
                "priority_model": semantic_backpressure_priority_model,
                "theory": (
                    "SHORTEST_REMAINING_MANDATORY_ROUTE_PRIORITY_PLUS_"
                    "BACKPRESSURE_SIGN_DESCENT"
                ),
                "strict_zero_tie_holds_incumbent": True,
                "remaining_stage_lower_bounds": {
                    "ordinary_current": 1,
                    "must_return_source": 2,
                    "realized_target": 1,
                    "may_call_and_return": 3,
                },
                "compiled_may_call_effects": [
                    effect.to_mapping() for effect in program_may_call_effects
                ],
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "semantic_materialized_pressure_probe": {
                "enabled": materialized_probe_gate is not None,
                "policy": (
                    "AUTHORIZATION_GATED_BATCHED_PRESSURE_RESPONSE_WHEN_"
                    "PUBLIC_BACKLOG_IS_MATERIALIZED_AND_PL_ALIGNED"
                ),
                "minimum_component_budget_bytes": minimum_component_budget_bytes,
                "minimum_materialized_pending_imbalance": (
                    minimum_materialized_pending_imbalance
                ),
                "minimum_budget_is_public_cmm_capability": True,
                "maximum_actions_per_direction": (
                    maximum_probe_actions_per_direction
                ),
                "maximum_movement_bytes_per_direction": (
                    maximum_probe_movement_bytes
                ),
                "rearm_after_idle_cuts": probe_rearm_after_idle_cuts,
                "persistent_pressure_extension_after_cuts": (
                    persistent_pressure_extension_after_cuts
                ),
                "persistent_pressure_extension_bytes": (
                    persistent_pressure_extension_bytes
                ),
                "maximum_persistent_pressure_extensions_per_direction": (
                    max_persistent_pressure_extensions_per_direction
                ),
                "maximum_protected_shrink_fraction_per_action": (
                    maximum_protected_shrink_fraction
                ),
                "credit_is_measured_os_improvement": False,
                "requires_public_materialized_pressure": True,
                "requires_fresh_cmm_state_stamp": True,
                "sub_breakpoint_batching": (
                    "WEIGHTED_WAITING_DEBT_VS_TRANSITION_UPPER"
                ),
                "service_progress_interface": (
                    "NORMALIZED_NEXT_BREAKPOINT_PROGRESS"
                ),
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "semantic_direction_persistence": {
                "enabled": bool(
                    semantic_backpressure_admission
                    and semantic_backpressure_priority_model
                    == CONTINUATION_ALTERNATIVE_INTERVAL
                    and full_action_rule
                    == OS_SANCTIONED_SEMANTIC_PARETO_DESCENT
                ),
                "policy": "PERSIST_ROBUST_SEMANTIC_DIRECTION_NOT_CANDIDATE_ID",
                "ephemeral_candidate_binding": True,
                "required_stable_cuts": required_stable_cuts,
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "unrealized_may_call_probe_lease": {
                "enabled": unrealized_may_call_probe_lease is not None,
                "policy": (
                    "ONE_SOURCEWARD_PROBE_UNLESS_REALIZED_ROBUST_DESCENT"
                ),
                "scope": "COMPILED_MAY_CALL_EFFECT",
                "targetward_actions_limited": False,
                "materialized_return_disables_lease": True,
                "budget_unit": "GPU_MEMORY_BYTES",
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "censored_donor_protection": {
                "enabled": censored_donor_protection,
                "policy": (
                    "WITHHOLD_SHRINK_FROM_HORIZON_CENSORED_SERVICE_DONOR"
                ),
                "response_unit": "SECONDS_AND_CENSOR_STATUS",
                "future_trace_suffix_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "diagnostic_semantic_loan_cap": {
                "enabled": diagnostic_semantic_loan_cap_bytes is not None,
                "maximum_outstanding_bytes": diagnostic_semantic_loan_cap_bytes,
                "accounting": "CUMULATIVE_COMMITTED_LEDGER",
                "optimization_composition": "FILTER_THEN_REOPTIMIZE",
                "comparison_unit": "GPU_MEMORY_BYTES",
                "evidence_class": (
                    "DIAGNOSTIC_ORACLE_MECHANISM_PROBE_NOT_FINAL_CMM_CERTIFICATE"
                ),
                "future_trace_suffix_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            },
            "maximum_actions": maximum_actions,
            "minimum_probe_active_root_count": minimum_probe_active_root_count,
            "termination_authority": (
                "WORKLOAD_RESULT"
                if workload_result_path is not None
                else "MAXIMUM_ACTIONS"
            ),
            "workload_result_path": (
                str(workload_result_path.resolve())
                if workload_result_path is not None
                else None
            ),
            # The controller consumes only the newest closed quote.  Writing
            # every historical decision on every poll made the control plane
            # quadratic in run length.  Keep a bounded live snapshot; the
            # completed report still contains the full audit for compatibility.
            "decision_audit": (
                decisions
                if valid is not None
                else decisions[-_ONLINE_SNAPSHOT_DECISIONS:]
            ),
            "decision_audit_snapshot_truncated": (
                valid is None and len(decisions) > _ONLINE_SNAPSHOT_DECISIONS
            ),
            "gmm_decision_timings": (
                gmm_decision_timings
                if valid is not None
                else gmm_decision_timings[-_ONLINE_SNAPSHOT_DECISIONS:]
            ),
            "gmm_decision_timing_count": len(gmm_decision_timings),
            "runtime_overhead_summary": {
                "gmm_allocation_decision": {
                    **_timing_summary(gmm_decision_timings),
                    "boundary": "CLOSED_PUBLIC_QUOTE_TO_ALLOCATION_DECISION",
                    "includes_cmm_binding": False,
                    "includes_component_transition": False,
                },
                "component_budget_transition": {
                    **_timing_summary(resize_timings),
                    "shrink": _timing_summary(
                        [
                            timing
                            for timing in resize_timings
                            if timing.get("direction") == "SHRINK"
                        ]
                    ),
                    "grow": _timing_summary(
                        [
                            timing
                            for timing in resize_timings
                            if timing.get("direction") == "GROW"
                        ]
                    ),
                    "boundary": "BUDGET_COMMIT_TO_STRONG_TERMINAL",
                },
            },
            # Actions and rejection records are diagnostic history too.  They
            # used to remain unbounded even after decision_audit was capped,
            # so a pathological live run could still make every atomic
            # snapshot grow.  Preserve the complete history only in the
            # terminal report; the online controller needs the recent tail
            # and the explicit counters.
            "actions": (
                actions
                if valid is not None
                else actions[-_ONLINE_SNAPSHOT_DECISIONS:]
            ),
            "action_count": len(actions),
            "pre_actuation_rejections": (
                pre_actuation_rejections
                if valid is not None
                else pre_actuation_rejections[-_ONLINE_SNAPSHOT_DECISIONS:]
            ),
            "pre_actuation_rejection_count": len(pre_actuation_rejections),
            "binding_infeasibility_backoff": {
                "seconds": float(infeasible_binding_backoff_seconds),
                "progress_retry_seconds": float(
                    infeasible_binding_progress_retry_seconds
                ),
                "progress_retry_completions": int(
                    infeasible_binding_progress_retry_completions
                ),
                "cached_target_count": len(binding_infeasibility_cache),
                "suppression_count": binding_backoff_suppression_count,
                "service_feasibility_recovery_bypasses_backoff": True,
                "donor_drain_rearms_early": True,
                "public_donor_progress_rearms_early": True,
                "component_native_state_used": False,
            },
            "pending_cmm_reclaim_transition": (
                None
                if pending_reclaim_transition is None
                else {
                    "direction": [
                        {"component_id": component, "sign": sign}
                        for component, sign in pending_reclaim_transition[
                            "direction"
                        ]
                    ],
                    "target_budgets": dict(
                        pending_reclaim_transition["target_budgets"]
                    ),
                    "authorized_tick": int(
                        pending_reclaim_transition["authorized_tick"]
                    ),
                    "refresh_count": int(
                        pending_reclaim_transition["refresh_count"]
                    ),
                    "component_native_state_used": False,
                    "component_type_used": False,
                }
            ),
            "post_actuation_evidence": (
                post_actuation_evidence_gate.to_mapping()
            ),
            "coalesced_historical_quote_count": (
                coalesced_historical_quote_count
            ),
            "objective": "MIN_EXPECTED_ROOT_FLOW_TIME_WITH_SWITCHING_COST",
            "trust_region": action_projection,
            "component_policy_input": "PUBLIC_OPAQUE_EXPECTED_COST_ONLY",
            "native_component_state_visible_to_policy": False,
            "heterogeneous_components_started": False,
        }
        atomic_write_json(output, result)
        return result

    report(status="WAITING_FOR_ACTION", valid=None)
    # The sidecar is an atomic latest-value file.  Do not parse it on every
    # polling sleep: before this guard the controller repeatedly decoded the
    # entire growing quote history even when no new tick had been published.
    last_sidecar_signature: tuple[int, int] | None = None
    while time.monotonic() < deadline:
        terminal = _workload_terminal(workload_result_path)
        if terminal is not None:
            if pending_reclaim_transition is not None:
                KVCachedRuntimeAdapter(
                    component_bindings,
                    semantic_epoch=int(
                        pending_reclaim_transition["semantic_epoch"]
                    ),
                    capture_id_prefix=f"{run_id}:workload-terminal",
                ).clear_reclaim_intents(
                    decision_id=f"{run_id}:workload-terminal:clear-drain"
                )
                pending_reclaim_transition = None
            if event_treatment is not None and terminal[1]:
                event_treatment.mark_workload_terminal()
            return report(status=terminal[0], valid=terminal[1])
        try:
            sidecar_stat = sidecar_output.stat()
            sidecar_signature = (sidecar_stat.st_mtime_ns, sidecar_stat.st_size)
        except OSError:
            sidecar_signature = None
        if sidecar_signature == last_sidecar_signature:
            time.sleep(poll_interval_s)
            continue
        last_sidecar_signature = sidecar_signature
        sidecar = load_json_object(sidecar_output) or {}
        unseen_rows = sorted(
            (
                row
                for row in sidecar.get("decisions") or ()
                if isinstance(row, Mapping)
                and isinstance(row.get("tick"), int)
                and int(row["tick"]) not in seen_ticks
            ),
            key=lambda row: int(row["tick"]),
        )
        # The sidecar is an append-only audit stream, but the online allocator
        # is a latest-value controller.  Replaying old coherent cuts makes the
        # controller chase workload phases that have already ended and spends
        # most of a short semantic lease on obsolete quote evaluation.  Mark
        # the full snapshot consumed and evaluate only its newest closed quote.
        seen_ticks.update(int(row["tick"]) for row in unseen_rows)
        quote_rows = [
            row for row in unseen_rows if row.get("status") == "QUOTE_SHADOW_READY"
        ]
        if len(quote_rows) > 1:
            coalesced_historical_quote_count += len(quote_rows) - 1
        rows = quote_rows[-1:]
        for row in rows:
            tick = int(row["tick"])
            active_gmm_decision_timing = {
                "tick": tick,
                "started_at_monotonic_ns": time.monotonic_ns(),
                "started_at_cpu_ns": time.process_time_ns(),
                "decision_audit_start_index": len(decisions),
            }
            post_actuation_evidence = (
                post_actuation_evidence_gate.observe(
                    row.get("serving_info")
                )
            )
            # One closed public quote is one episode observation.  Several
            # policy branches may subsequently turn the same probe into a
            # HOLD, but they must not feed a second empty observation for the
            # same tick: doing so resets consecutive saturated-pressure cuts
            # immediately after incrementing them and makes the bounded
            # second tranche unreachable.
            materialized_probe_cut_observed = False
            expected = row.get("expected_cost_shadow") or {}
            public_minimum_budget_by_component = (
                _public_minimum_service_budgets(
                    expected,
                    arm=arm,
                    baseline=minimum_budget_by_component,
                )
            )
            semantic_probe = None
            semantic_probe_receiver_waiting_mass = 0.0
            semantic_probe_global_active_mass = 0.0
            semantic_probe_source = expected
            probe_active = False
            # The same route-epoch byte floor must bound both selection of a
            # semantic pressure probe and the later Full admission check.
            # Previously the probe first chose a remote candidate using only
            # the static component minimum; Full then rejected that candidate
            # against the live MUST_RETURN floor.  Because a probe shadow is a
            # deliberate two-point surface, a safe intermediate candidate was
            # no longer visible and the controller held indefinitely despite
            # a severe public queue imbalance.
            protected_budget_decision = None
            cost_surface_available = expected.get("available") is True
            backlog_signal = None
            if materialized_probe_gate is not None:
                try:
                    backlog_candidate_budgets = (
                        public_candidate_budget_vectors(expected)
                    )
                    backlog_current_candidate_id = str(
                        row.get("current_candidate_id")
                        or (expected.get("ours_full") or {}).get(
                            "current_candidate_id"
                        )
                        or ""
                    )
                    backlog_signal = public_backlog_signal(
                        row.get("serving_info"),
                        component_ids=tuple(sorted(component_domain)),
                        minimum_pending_imbalance=(
                            minimum_materialized_pending_imbalance
                        ),
                        current_budget_bytes=backlog_candidate_budgets[
                            backlog_current_candidate_id
                        ],
                    )
                except (KeyError, MaterializedPressureProbeError):
                    # Missing or stale queue counters do not invalidate a
                    # closed expected-cost cut; they merely disable this
                    # optional pressure response for the cut.
                    backlog_signal = None
            materialized_backlog_response = bool(
                backlog_signal is not None
                and backlog_signal.active
                and post_actuation_evidence.settled
                and (
                    not cost_surface_available
                    or _cost_surface_is_uncertain_at_incumbent(expected)
                )
            )
            probe_requested = bool(
                arm == "OURS_FULL"
                and materialized_backlog_response
            )
            if (
                arm == "OURS_FULL"
                and not cost_surface_available
                and not probe_requested
                and not _service_feasibility_recovery_required(expected)
            ):
                decisions.append(
                    {
                        "schema_version": (
                            "ame.materialized-pressure-probe.v1"
                        ),
                        "tick": tick,
                        "status": (
                            "WAITING_FOR_POST_ACTUATION_EVIDENCE"
                            if not post_actuation_evidence.settled
                            else "WAITING_FOR_MATERIALIZED_BACKLOG_WITH_UNAVAILABLE_COST_SURFACE"
                        ),
                        "public_backlog_signal": (
                            None
                            if backlog_signal is None
                            else backlog_signal.to_mapping()
                        ),
                        "cost_surface_available": False,
                        "service_feasibility_recovery": False,
                        "post_actuation_evidence": (
                            post_actuation_evidence.to_mapping()
                        ),
                        "component_native_state_used": False,
                        "component_type_used": False,
                        "future_trace_suffix_used": False,
                    }
                )
                if materialized_probe_gate is not None:
                    _preserve_materialized_probe_episode_across_hold(
                        materialized_probe_gate,
                        tick=tick,
                        pressure_idle=(
                            backlog_signal is not None
                            and not backlog_signal.active
                        ),
                    )
                continue
            if probe_requested:
                # Two public situations need a bounded response instead of a
                # minimum-byte lattice walk: the recovery-cost surface may be
                # warming or uncertainty may leave the incumbent authorized,
                # but in both cases a persistent public service backlog and
                # the PL frontier must first agree on a direction.  Cost
                # uncertainty alone is not actuation authority.
                if materialized_probe_gate is None:
                    if not cost_surface_available:
                        continue
                    probe_requested = False
                else:
                    frontier_for_probe = row.get("frontier") or {}
                    active_root_count = int(
                        frontier_for_probe.get("active_root_count") or 0
                    )
                    if (
                        minimum_probe_active_root_count > 0
                        and active_root_count < minimum_probe_active_root_count
                    ):
                        decisions.append(
                            {
                                "schema_version": "ame.materialized-pressure-probe.v1",
                                "tick": tick,
                                "status": "SEMANTIC_PROBE_STARTUP_GUARD",
                                "active_root_count": active_root_count,
                                "minimum_active_root_count": (
                                    minimum_probe_active_root_count
                                ),
                                "public_backlog_signal": (
                                    None
                                    if backlog_signal is None
                                    else backlog_signal.to_mapping()
                                ),
                                "component_native_state_used": False,
                                "component_type_used": False,
                                "page_count_used": False,
                            }
                        )
                        _preserve_materialized_probe_episode_across_hold(
                            materialized_probe_gate,
                            tick=tick,
                        )
                        materialized_probe_cut_observed = True
                        if not cost_surface_available:
                            continue
                        probe_requested = False
            if probe_requested:
                frontier_for_probe = row.get("frontier") or {}
                try:
                    candidate_budgets = public_candidate_budget_vectors(expected)
                    current_candidate_id = str(
                        row.get("current_candidate_id")
                        or (expected.get("ours_full") or {}).get(
                            "current_candidate_id"
                        )
                        or ""
                    )
                    available_ids = (
                        (row.get("candidate_availability") or {}).get(
                            "available_candidate_ids"
                        )
                        or tuple(candidate_budgets)
                    )
                    pool_accounting = expected.get(
                        "candidate_pool_accounting"
                    ) or {}
                    current_pool_accounting = pool_accounting.get(
                        current_candidate_id
                    ) or {}
                    probe_minimum_budget_bytes = dict(
                        public_minimum_budget_by_component
                    )
                    if protected_budget_guard is not None:
                        protected_budget_decision = (
                            protected_budget_guard.observe(
                                frontier=frontier_for_probe,
                                current_budgets=candidate_budgets[
                                    current_candidate_id
                                ],
                            )
                        )
                        for component, floor in (
                            protected_budget_decision.get(
                                "protected_target_floor_bytes"
                            )
                            or {}
                        ).items():
                            probe_minimum_budget_bytes[str(component)] = max(
                                int(floor),
                                int(
                                    probe_minimum_budget_bytes.get(
                                        str(component), 0
                                    )
                                ),
                            )
                    probe_kwargs = {
                        "frontier": row.get("frontier") or {},
                        "candidate_budgets": candidate_budgets,
                        "current_candidate_id": current_candidate_id,
                        "available_candidate_ids": available_ids,
                        "minimum_target_budget_bytes": (
                            probe_minimum_budget_bytes
                        ),
                        "current_reserve_bytes": int(
                            current_pool_accounting.get("reserve_bytes") or 0
                        ),
                        "maximum_protected_shrink_fraction": (
                            maximum_protected_shrink_fraction
                        ),
                        "serving_info": row.get("serving_info"),
                    }
                    # First recover the PL-aligned direction over the complete
                    # CMM-advertised neighborhood.  Candidate selection is
                    # then repeated inside the current byte trust region.
                    # Keeping these two questions separate matters when the
                    # residual credit is smaller than one allocation unit:
                    # the direction remains observable even though no target
                    # currently fits the base episode.
                    directional_probe = choose_materialized_pressure_probe(
                        **probe_kwargs,
                        maximum_movement_bytes=None,
                    )
                    raw_directional_alignment = (
                        directional_probe.alignment
                        if directional_probe.semantic_alignment is None
                        else directional_probe.semantic_alignment
                    )
                    established_episode_continuation = (
                        _established_episode_pressure_continuation(
                            materialized_probe_gate,
                            directional_probe,
                            backlog_signal,
                        )
                    )
                    established_episode_floor_batching = (
                        _established_episode_floor_batching(
                            materialized_probe_gate,
                            directional_probe,
                            backlog_signal,
                        )
                    )
                    # A queue-only direction is an OS fact, not a PL
                    # certificate.  When the normal cost surface exists, a
                    # batched Full response additionally requires positive
                    # materialized semantic alignment.  A previously
                    # PL-certified and committed episode may survive a
                    # semantically silent cut while public receiver/donor
                    # pressure remains aligned; negative PL evidence still
                    # closes this path.  The unavailable-cost liveness
                    # fallback retains its older queue-guard escape.
                    if (
                        materialized_backlog_response
                        and (
                            not directional_probe.queue_direction_guard
                            or (
                                raw_directional_alignment <= 1e-9
                                and not established_episode_continuation
                            )
                        )
                    ):
                        decisions.append(
                            {
                                **directional_probe.to_mapping(),
                                "tick": tick,
                                "status": (
                                    "MATERIALIZED_BACKLOG_REQUIRES_PL_ALIGNMENT"
                                ),
                                "public_backlog_signal": (
                                    backlog_signal.to_mapping()
                                    if backlog_signal is not None
                                    else None
                                ),
                            }
                        )
                        _preserve_materialized_probe_episode_across_hold(
                            materialized_probe_gate,
                            tick=tick,
                        )
                        materialized_probe_cut_observed = True
                        semantic_probe = None
                        probe_requested = False
                        stable_probe_cuts = 0
                    else:
                        remaining_before = (
                            materialized_probe_gate.remaining_movement_bytes
                        )
                        # The extension is intentionally narrower than an
                        # idle re-arm.  It preserves all movement already
                        # charged to this direction and is available only
                        # when (1) the base tranche cannot contain the
                        # advertised aligned step, (2) receiver backlog is
                        # still materialized, and (3) the donor has no public
                        # pending work.  Component-internal request sizes and
                        # memory semantics never cross this boundary.
                        saturated_pressure = bool(
                            directional_probe.direction is not None
                            and remaining_before is not None
                            and (
                                directional_probe.movement_bytes
                                > remaining_before
                                or (
                                    materialized_probe_gate
                                    .persistent_pressure_near_saturation
                                )
                            )
                            and backlog_signal is not None
                            and backlog_signal.active
                            and backlog_signal.minimum_pending <= 0.0
                        )
                        stable_probe_cuts = materialized_probe_gate.observe(
                            tick=tick,
                            direction=directional_probe.direction,
                            saturated_pressure=saturated_pressure,
                        )
                        materialized_probe_cut_observed = True
                        semantic_probe = choose_materialized_pressure_probe(
                            **probe_kwargs,
                            batch_floor_safe_move=(
                                established_episode_floor_batching
                            ),
                            maximum_movement_bytes=(
                                max(
                                    1,
                                    materialized_probe_gate
                                    .next_action_movement_limit_bytes,
                                )
                                if materialized_probe_gate
                                .next_action_movement_limit_bytes
                                is not None
                                else None
                            ),
                        )
                        if (
                            established_episode_continuation
                            and semantic_probe.target_candidate_id is not None
                        ):
                            semantic_probe = replace(
                                semantic_probe,
                                status=(
                                    "SEMANTIC_ESTABLISHED_EPISODE_CONTINUATION"
                                ),
                            )
                    if semantic_probe is None:
                        stable_probe_cuts = 0
                except (MaterializedPressureProbeError, TypeError, ValueError) as exc:
                    _preserve_materialized_probe_episode_across_hold(
                        materialized_probe_gate,
                        tick=tick,
                    )
                    materialized_probe_cut_observed = True
                    decisions.append(
                        {
                            "schema_version": "ame.materialized-pressure-probe.v1",
                            "tick": tick,
                            "status": "SEMANTIC_PROBE_ERROR",
                            "error": f"{type(exc).__name__}: {exc}",
                            "component_native_state_used": False,
                        }
                    )
                    if not cost_surface_available:
                        continue
                    semantic_probe = None
                    probe_requested = False
                if not probe_requested:
                    semantic_probe = None
            if probe_requested and semantic_probe is not None:
                if semantic_probe.target_candidate_id is None:
                    decisions.append(
                        {
                            **semantic_probe.to_mapping(),
                            "tick": tick,
                            "stable_cut_count": stable_probe_cuts,
                            "required_stable_cuts": required_stable_cuts,
                            "public_backlog_signal": (
                                None
                                if backlog_signal is None
                                else backlog_signal.to_mapping()
                            ),
                        }
                    )
                    if not cost_surface_available:
                        continue
                    semantic_probe = None
                    probe_requested = False
            if probe_requested and semantic_probe is not None:
                receiver_ids = tuple(
                    component
                    for component, sign in semantic_probe.direction_vector
                    if sign > 0
                )
                semantic_probe_receiver_waiting_mass = sum(
                    max(
                        0.0,
                        float(semantic_probe.pressure.get(component, 0.0)),
                    )
                    for component in receiver_ids
                )
                semantic_probe_global_active_mass = sum(
                    max(0.0, float(value))
                    for value in semantic_probe.pressure.values()
                )
                materialized_probe_gate.accrue_waiting_debt(
                    tick=tick,
                    receiver_weighted_waiting_mass=(
                        semantic_probe_receiver_waiting_mass
                    ),
                    control_interval_seconds=float(control_interval_seconds),
                )
                if not materialized_probe_gate.authorized:
                    decisions.append(
                        {
                            **semantic_probe.to_mapping(),
                            "tick": tick,
                            "status": "SEMANTIC_PROBE_WAITING_FOR_PERSISTENCE",
                            "stable_cut_count": stable_probe_cuts,
                            "required_stable_cuts": required_stable_cuts,
                            "public_backlog_signal": (
                                None
                                if backlog_signal is None
                                else backlog_signal.to_mapping()
                            ),
                        }
                    )
                    # Do not let the ordinary uncertain path issue a small
                    # edge while the batched response is collecting its
                    # required stable cuts.
                    continue
                if not materialized_probe_gate.admits_movement(
                    semantic_probe.movement_bytes
                ):
                    decisions.append(
                        {
                            **semantic_probe.to_mapping(),
                            "tick": tick,
                            "status": "SEMANTIC_PROBE_MOVEMENT_CAP_REACHED",
                            "stable_cut_count": stable_probe_cuts,
                            "required_stable_cuts": required_stable_cuts,
                            "movement_cap_bytes": (
                                materialized_probe_gate.max_movement_bytes_per_direction
                            ),
                            "materialized_pressure_episode": (
                                materialized_probe_gate.to_mapping()
                            ),
                            "public_backlog_signal": (
                                None
                                if backlog_signal is None
                                else backlog_signal.to_mapping()
                            ),
                        }
                    )
                    continue
                try:
                    expected = build_probe_shadow(expected, probe=semantic_probe)
                except MaterializedPressureProbeError as exc:
                    _preserve_materialized_probe_episode_across_hold(
                        materialized_probe_gate,
                        tick=tick,
                    )
                    decisions.append(
                        {
                            **semantic_probe.to_mapping(),
                            "tick": tick,
                            "status": "SEMANTIC_PROBE_ERROR",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                    )
                    continue
                probe_active = True
            if not probe_active:
                # ``available`` closes the entire candidate cost surface.  It
                # may be false while the OS arm still has a closed incumbent,
                # a feasible preferred direction, and an adjacent public
                # quote.  The confidence-bounded OS policy is allowed to use
                # that local information: an uncertain optimum is projected
                # onto the minimum improving byte edge, then guarded by
                # temporal persistence and fresh CMM binding.  Full instead
                # uses the semantic materialized-pressure fallback above.
                if (
                    materialized_probe_gate is not None
                    and not probe_requested
                    and not materialized_probe_cut_observed
                ):
                    # A normal HOLD cut is not a new pressure episode.  In
                    # particular, the expected-cost surface can alternate
                    # between ``uncertain`` and ``available`` while the same
                    # public queue imbalance persists.  Resetting here used
                    # to refund the cumulative movement credit on every such
                    # cut, allowing a sequence of individually bounded moves
                    # to walk one component all the way to its floor.  Feed
                    # an empty observation to the gate instead: it preserves
                    # the committed direction/movement ledger across short
                    # gaps and uses the explicit idle-cut rearm policy for a
                    # genuinely later episode.
                    _preserve_materialized_probe_episode_across_hold(
                        materialized_probe_gate,
                        tick=tick,
                        pressure_idle=(
                            backlog_signal is not None
                            and not backlog_signal.active
                        ),
                    )
            liveness_recovery_required = (
                _service_feasibility_recovery_required(expected)
            )
            loan_admission = None
            if loan_ledger is not None and not liveness_recovery_required:
                current_budget = _incumbent_public_budget_vector(
                    expected, arm=arm
                )
                frontier = row.get("frontier") or {}
                try:
                    loan_ledger.observe(
                        current_budgets=current_budget,
                        exact_return_mass=(frontier.get("residency_mass") or {}),
                    )
                except SemanticLoanLedgerError:
                    if current_budget == loan_ledger.current_budgets:
                        raise
                    # The quote sidecar and transaction controller are
                    # independent processes.  After commit, a few already
                    # captured cuts may still carry the pre-commit incumbent.
                    # They are causally stale, not an external budget change.
                    decisions.append(
                        {
                            "schema_version": (
                                "ame.semantic-loan-budget-barrier.v1"
                            ),
                            "tick": tick,
                            "status": "STALE_PRECOMMIT_BUDGET_CUT",
                            "observed_budget_bytes": current_budget,
                            "committed_budget_bytes": (
                                loan_ledger.current_budgets
                            ),
                            "future_trace_suffix_used": False,
                            "component_native_state_used": False,
                            "component_type_used": False,
                            "page_count_used": False,
                        }
                    )
                    continue
                expected, loan_admission = apply_semantic_loan_admission(
                    expected,
                    quote_arm=arm,
                    ledger=loan_ledger,
                    maximum_outstanding_bytes=int(
                        diagnostic_semantic_loan_cap_bytes or 0
                    ),
                )
            censored_donor_admission = None
            if censored_donor_protection and not liveness_recovery_required:
                expected, censored_donor_admission = (
                    apply_censored_donor_admission(expected)
                )
            backpressure_admission = None
            if (
                semantic_backpressure_admission
                and not liveness_recovery_required
            ):
                frontier = row.get("frontier")
                if not isinstance(frontier, Mapping):
                    raise OnlineBudgetControllerError(
                        "semantic backpressure admission requires a public frontier"
                    )
                if (
                    protected_budget_guard is not None
                    and protected_budget_decision is None
                ):
                    try:
                        incumbent_public_budgets = (
                            _incumbent_public_budget_vector(
                                expected, arm=arm
                            )
                        )
                    except OnlineBudgetControllerError as exc:
                        # The quote producer and transaction controller are
                        # independent processes.  Immediately after commit a
                        # causally stale cut may have neither the old nor the
                        # new incumbent domain.  This is a transient closed-
                        # quote wait, not a controller-fatal invariant.
                        decisions.append(
                            {
                                "schema_version": (
                                    "ame.receding-closed-quote-wait.v1"
                                ),
                                "tick": tick,
                                "status": (
                                    "WAITING_FOR_INCUMBENT_PUBLIC_QUOTE"
                                ),
                                "error": f"{type(exc).__name__}: {exc}",
                                "component_native_state_used": False,
                                "future_trace_suffix_used": False,
                            }
                        )
                        policy.mark_action_rejected()
                        continue
                    protected_budget_decision = protected_budget_guard.observe(
                        frontier=frontier,
                        current_budgets=incumbent_public_budgets,
                    )
                try:
                    expected, backpressure_admission = (
                        apply_semantic_backpressure_admission(
                            expected,
                            frontier=frontier,
                            quote_arm=arm,
                            priority_model=(
                                semantic_backpressure_priority_model
                            ),
                            may_call_effects=program_may_call_effects,
                            serving_info=row.get("serving_info"),
                            protected_target_floor_bytes=(
                                None
                                if protected_budget_decision is None
                                else protected_budget_decision.get(
                                    "protected_target_floor_bytes"
                                )
                            ),
                            # The materialized-pressure probe and the
                            # unresolved MAY_CALL option are different
                            # semantic facts.  A probe may replace the noisy
                            # cost surface, but it must not erase the
                            # STAY/CALL robust-readiness veto.
                            semantic_filter_enabled=(
                                not probe_active
                                or semantic_backpressure_priority_model
                                == CONTINUATION_ALTERNATIVE_INTERVAL
                            ),
                        )
                    )
                except SemanticBackpressureQuoteUnavailable as exc:
                    # Sidecar publication and controller observation are
                    # causally independent.  An absent allocation/quote row
                    # grants no action authority for this cut, but it is not
                    # a process-level invariant violation.  Hold the current
                    # allocation and require a fresh, closed public surface.
                    decisions.append(
                        {
                            "schema_version": (
                                "ame.receding-closed-quote-wait.v1"
                            ),
                            "tick": tick,
                            "status": (
                                "WAITING_FOR_SEMANTIC_BACKPRESSURE_QUOTE"
                            ),
                            "error": f"{type(exc).__name__}: {exc}",
                            "probe_active": probe_active,
                            "component_native_state_used": False,
                            "future_trace_suffix_used": False,
                        }
                    )
                    policy.mark_action_rejected()
                    continue
            phase_probe = None
            if phase_lease is not None:
                frontier = row.get("frontier")
                if not isinstance(frontier, Mapping):
                    raise OnlineBudgetControllerError(
                        "semantic phase lease requires a public frontier"
                    )
                phase_probe = phase_lease.observe(
                    frontier=frontier,
                    action_candidate_present=False,
                    incumbent_service_safe=_incumbent_publicly_service_safe(
                        expected, arm=arm
                    ),
                )
                if phase_probe.phase_changed:
                    # Candidate persistence from a previous program phase is
                    # not evidence in the new one.
                    policy.mark_action_rejected()
            route_epoch_probe = None
            if route_epoch_lease is not None:
                frontier = row.get("frontier")
                if not isinstance(frontier, Mapping):
                    raise OnlineBudgetControllerError(
                        "semantic route-epoch lease requires a public frontier"
                    )
                route_epoch_probe = route_epoch_lease.observe(
                    frontier=frontier,
                    action_candidate_present=False,
                    incumbent_service_safe=_incumbent_publicly_service_safe(
                        expected, arm=arm
                    ),
                )
                if route_epoch_probe.route_epoch_changed:
                    # A different route orientation is a new regenerative
                    # episode; preference persistence from the old one is not
                    # causal evidence for an action in this episode.
                    policy.mark_action_rejected()
            try:
                decision = policy.observe(
                    tick=tick,
                    observed_at_monotonic_ns=int(
                        row.get("finished_at_monotonic_ns")
                        or row["captured_at_monotonic_ns"]
                    ),
                    expected_cost_shadow=expected,
                    arm=arm,
                )
            except ExpectedCostRecedingPolicyError as exc:
                # A semantic admission filter may temporarily remove the
                # incumbent or preferred candidate after a materialized probe
                # is synthesized.  This is an ordinary closed-quote wait,
                # not a controller fault; keep the online loop alive and
                # require a fresh sidecar cut before retrying.
                decisions.append(
                    {
                        "schema_version": "ame.receding-closed-quote-wait.v1",
                        "tick": tick,
                        "status": "WAITING_FOR_CLOSED_QUOTE",
                        "error": f"{type(exc).__name__}: {exc}",
                        "probe_active": probe_active,
                        "component_native_state_used": False,
                        "future_trace_suffix_used": False,
                    }
                )
                policy.mark_action_rejected()
                continue
            materialized_pressure_decision_override = None
            if probe_active and semantic_probe is not None:
                (
                    decision,
                    materialized_pressure_decision_override,
                ) = _authorize_materialized_pressure_decision(
                    decision,
                    probe=semantic_probe,
                    stable_probe_cuts=stable_probe_cuts,
                    required_stable_cuts=required_stable_cuts,
                    minimum_dwell_seconds=minimum_dwell_seconds,
                    backpressure_admission=backpressure_admission,
                )
            # The Full PL admission layer can produce a bounded parentward
            # recovery objective even when the ordinary OS/Full joint-cost
            # minimizer reports ``semantic_veto``.  Carry that public
            # certificate into the receding decision with its own persistence
            # counter; otherwise the candidate is merely marked admissible
            # and is discarded by the OS sanction gate before actuation.
            recovery_override = (
                (backpressure_admission or {}).get(
                    "semantic_recovery_override_selection"
                )
                if backpressure_admission is not None
                else None
            )
            (
                recovery_override,
                recovery_episode_projection,
            ) = _project_recovery_override_to_semantic_episode(
                recovery_override,
                gate=materialized_probe_gate,
                expected_cost_shadow=expected,
                backpressure_admission=backpressure_admission,
            )
            recovery_candidate = (
                str(recovery_override.get("candidate_id"))
                if isinstance(recovery_override, Mapping)
                and recovery_override.get("candidate_id")
                else None
            )
            recovery_direction = (
                None
                if recovery_candidate is None
                else _candidate_budget_direction(
                    expected, candidate_id=recovery_candidate
                )
            )
            if recovery_candidate is None or recovery_direction is None:
                recovery_override_direction = None
                recovery_override_stable_cuts = 0
            elif recovery_direction == recovery_override_direction:
                recovery_override_stable_cuts += 1
            else:
                recovery_override_direction = recovery_direction
                recovery_override_stable_cuts = 1
            recovery_improvement_seconds = (
                0.0
                if recovery_candidate is None
                else _closed_joint_candidate_improvement_seconds(
                    expected, candidate_id=recovery_candidate
                )
            )
            recovery_debt_reduction_seconds = (
                _certified_recovery_debt_reduction_seconds(
                    recovery_override
                )
            )
            recovery_effective_improvement_seconds = max(
                recovery_improvement_seconds,
                recovery_debt_reduction_seconds,
            )
            recovery_switching_threshold_seconds = max(
                float(decision.transition_mean_seconds),
                float(decision.transition_upper_seconds),
            )
            recovery_override_amortized = bool(
                recovery_candidate is not None
                and recovery_effective_improvement_seconds
                > recovery_switching_threshold_seconds
            )
            if recovery_candidate is not None and recovery_override_amortized:
                dwell_ok = (
                    decision.dwell_elapsed_seconds is None
                    or decision.dwell_elapsed_seconds >= minimum_dwell_seconds
                )
                override_status = (
                    "RECEDING_SWITCH_AUTHORIZED"
                    if recovery_override_stable_cuts >= required_stable_cuts
                    and dwell_ok
                    else "WAITING_FOR_TEMPORAL_PERSISTENCE"
                )
                decision = replace(
                    decision,
                    global_preferred_candidate_id=recovery_candidate,
                    bounded_candidate_id=recovery_candidate,
                    expected_improvement_seconds=(
                        recovery_effective_improvement_seconds
                    ),
                    stable_cut_count=max(
                        int(decision.stable_cut_count),
                        int(recovery_override_stable_cuts),
                    ),
                    semantic_veto=False,
                    confidence_status="SEMANTIC_RECOVERY_COST_AMORTIZED",
                    status=override_status,
                )
            decision, pl_only_materialized_backlog_gate = (
                _gate_pl_only_action_on_materialized_backlog(
                    decision,
                    expected_cost_shadow=expected,
                    serving_info=row.get("serving_info"),
                    component_ids=tuple(sorted(component_domain)),
                    minimum_pending_imbalance=(
                        minimum_materialized_pending_imbalance
                    ),
                    materialized_pressure_response=bool(
                        probe_active and semantic_probe is not None
                    ),
                )
            )
            if (
                pl_only_materialized_backlog_gate is not None
                and pl_only_materialized_backlog_gate.get("authorized") is False
            ):
                policy.mark_action_rejected()
            decision_row = {
                **decision.to_mapping(),
                "semantic_identity": semantic_identity(row, run_id),
                "liveness_invariant_precedes_cost_and_retention": (
                    liveness_recovery_required
                ),
                "post_actuation_evidence": (
                    post_actuation_evidence.to_mapping()
                ),
            }
            if recovery_candidate is not None:
                decision_row["semantic_recovery_override_stable_cuts"] = (
                    recovery_override_stable_cuts
                )
                decision_row["semantic_recovery_override_cost_gate"] = {
                    "candidate_id": recovery_candidate,
                    "closed_joint_improvement_seconds": (
                        recovery_improvement_seconds
                    ),
                    "certified_recovery_debt_reduction_seconds": (
                        recovery_debt_reduction_seconds
                    ),
                    "effective_improvement_seconds": (
                        recovery_effective_improvement_seconds
                    ),
                    "switching_threshold_seconds": (
                        recovery_switching_threshold_seconds
                    ),
                    "amortized": recovery_override_amortized,
                    "fake_epsilon_credit_used": False,
                    "component_native_state_used": False,
                    "component_type_used": False,
                }
            if recovery_episode_projection is not None:
                decision_row["semantic_recovery_episode_projection"] = (
                    recovery_episode_projection
                )
            if semantic_probe is not None:
                decision_row["semantic_materialized_pressure_probe"] = (
                    semantic_probe.to_mapping()
                )
            if materialized_pressure_decision_override is not None:
                decision_row[
                    "semantic_materialized_pressure_decision_override"
                ] = materialized_pressure_decision_override
            if pl_only_materialized_backlog_gate is not None:
                decision_row["pl_only_materialized_backlog_gate"] = (
                    pl_only_materialized_backlog_gate
                )
            if loan_admission is not None:
                decision_row["semantic_loan_admission"] = loan_admission
            if censored_donor_admission is not None:
                decision_row["censored_donor_admission"] = (
                    censored_donor_admission
                )
            if backpressure_admission is not None:
                decision_row["semantic_backpressure_admission"] = (
                    backpressure_admission
                )
            if protected_budget_decision is not None:
                decision_row["semantic_protected_budget_guard"] = (
                    protected_budget_decision
                )
            lease_decision = None
            if phase_lease is not None:
                lease_decision = phase_lease.observe(
                    frontier=row["frontier"],
                    action_candidate_present=(decision.action_candidate_id is not None),
                    incumbent_service_safe=_incumbent_publicly_service_safe(
                        expected, arm=arm
                    ),
                )
                lease_mapping = dict(lease_decision.to_mapping())
                lease_mapping["phase_changed"] = bool(
                    phase_probe is not None and phase_probe.phase_changed
                )
                decision_row["semantic_phase_lease"] = lease_mapping
            route_epoch_decision = None
            if route_epoch_lease is not None:
                route_epoch_decision = route_epoch_lease.observe(
                    frontier=row["frontier"],
                    action_candidate_present=(decision.action_candidate_id is not None),
                    incumbent_service_safe=_incumbent_publicly_service_safe(
                        expected, arm=arm
                    ),
                )
                route_mapping = dict(route_epoch_decision.to_mapping())
                route_mapping["route_epoch_changed"] = bool(
                    route_epoch_probe is not None
                    and route_epoch_probe.route_epoch_changed
                )
                decision_row["semantic_route_epoch_lease"] = route_mapping
            decisions.append(decision_row)
            finish_gmm_decision_timing(decision_row)
            if (
                decision.action_candidate_id is not None
                and not post_actuation_evidence.settled
                and not decision.service_feasibility_recovery
            ):
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": (
                        "POST_ACTUATION_EVIDENCE_UNSETTLED"
                    ),
                }
                policy.mark_action_rejected()
                continue
            decision_direction = tuple(
                (str(component), int(sign))
                for component, sign in (decision.semantic_direction or ())
                if int(sign) != 0
            )
            if pending_reclaim_transition is not None:
                pending_direction = tuple(
                    pending_reclaim_transition["direction"]
                )
                if decision_direction and decision_direction != pending_direction:
                    KVCachedRuntimeAdapter(
                        component_bindings,
                        semantic_epoch=int(
                            pending_reclaim_transition["semantic_epoch"]
                        ),
                        capture_id_prefix=f"{run_id}:recede:{tick}:clear",
                    ).clear_reclaim_intents(
                        decision_id=f"{run_id}:recede:{tick}:direction-clear"
                    )
                    decisions[-1] = {
                        **decisions[-1],
                        "pending_cmm_reclaim_transition": {
                            "status": "CLEARED_ON_SEMANTIC_DIRECTION_CHANGE",
                            "previous_direction": [
                                {"component_id": component, "sign": sign}
                                for component, sign in pending_direction
                            ],
                            "observed_direction": [
                                {"component_id": component, "sign": sign}
                                for component, sign in decision_direction
                            ],
                            "component_native_state_used": False,
                            "component_type_used": False,
                        },
                    }
                    pending_reclaim_transition = None
                elif (
                    decision_direction == pending_direction
                    and time.monotonic()
                    >= float(pending_reclaim_transition["refresh_after"])
                ):
                    refresh_adapter = KVCachedRuntimeAdapter(
                        component_bindings,
                        semantic_epoch=int(
                            pending_reclaim_transition["semantic_epoch"]
                        ),
                        capture_id_prefix=(
                            f"{run_id}:recede:{tick}:refresh"
                        ),
                    )
                    refreshed = refresh_adapter.stage_reclaim_intents(
                        source_budgets=pending_reclaim_transition[
                            "source_budgets"
                        ],
                        target_budgets=pending_reclaim_transition[
                            "target_budgets"
                        ],
                        decision_id=(
                            f"{run_id}:recede:{tick}:refresh-drain"
                        ),
                        lease_seconds=float(
                            pending_reclaim_transition["lease_seconds"]
                        ),
                    )
                    pending_reclaim_transition["refresh_after"] = (
                        time.monotonic()
                        + float(pending_reclaim_transition["lease_seconds"])
                        / 2.0
                    )
                    pending_reclaim_transition["refresh_count"] = int(
                        pending_reclaim_transition["refresh_count"]
                    ) + 1
                    decisions[-1] = {
                        **decisions[-1],
                        "pending_cmm_reclaim_transition": {
                            "status": "LEASE_RENEWED_DURING_BINDING_WAIT",
                            "authorized_tick": int(
                                pending_reclaim_transition["authorized_tick"]
                            ),
                            "refresh_count": int(
                                pending_reclaim_transition["refresh_count"]
                            ),
                            "intents": [
                                {
                                    "component_instance_id": item[
                                        "component_instance_id"
                                    ],
                                    "active": bool(item["active"]),
                                    "target_budget_bytes": item[
                                        "target_budget_bytes"
                                    ],
                                    "expires_at_monotonic_ns": item[
                                        "expires_at_monotonic_ns"
                                    ],
                                }
                                for item in refreshed
                            ],
                            "component_native_state_used": False,
                            "component_type_used": False,
                        },
                    }
            target_id = decision.action_candidate_id
            if target_id is None:
                if unrealized_may_call_probe_lease is not None:
                    option_probe = unrealized_may_call_probe_lease.observe(
                        frontier=row["frontier"],
                        source_budget_bytes=None,
                        target_budget_bytes=None,
                        action_candidate_present=False,
                        incumbent_service_safe=_incumbent_publicly_service_safe(
                            expected, arm=arm
                        ),
                        sourceward_robust_descent=False,
                    )
                    decisions[-1] = {
                        **decisions[-1],
                        "unrealized_may_call_probe_lease": (
                            option_probe.to_mapping()
                        ),
                    }
                if event_treatment is not None:
                    event_decision = event_treatment.observe(
                        expected, os_decision=decision
                    )
                    decisions[-1] = {
                        **decisions[-1],
                        "semantic_event_decision": event_decision.to_mapping(),
                    }
                continue
            if not probe_active:
                # The OS/full estimator may temporarily prefer a lattice point
                # below the CMM-advertised arrival-safe floor while its
                # target-specific quote is warming.  Keep this public
                # capability as a final policy admission guard; the GMM still
                # does not inspect component-native capacity or request data.
                try:
                    floor_quotes = (
                        (expected.get("component_quotes") or {})
                        .get(arm, {})
                        .get(target_id, {})
                    )
                    below_floor = [
                        component
                        for component, quote in floor_quotes.items()
                        if int(quote.get("target_budget_bytes") or 0)
                        < public_minimum_budget_by_component.get(component, 0)
                    ]
                except (AttributeError, TypeError, ValueError):
                    below_floor = ["MALFORMED_PUBLIC_TARGET_QUOTE"]
                if below_floor:
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": (
                            "TARGET_BELOW_PUBLIC_MINIMUM_ADMISSION_FLOOR"
                        ),
                        "minimum_component_budget_bytes": (
                            dict(
                                sorted(
                                    public_minimum_budget_by_component.items()
                                )
                            )
                        ),
                        "below_floor_components": sorted(below_floor),
                    }
                    policy.mark_action_rejected()
                    continue
            if probe_active:
                probe_quotes = (
                    (semantic_probe_source.get("component_quotes") or {})
                    .get(arm, {})
                    .get(target_id, {})
                )
                if not isinstance(probe_quotes, Mapping) or not probe_quotes:
                    raise OnlineBudgetControllerError(
                        "semantic probe target quote is unavailable"
                    )
                current = {}
                target = {}
                for component, quote in probe_quotes.items():
                    if not isinstance(quote, Mapping):
                        raise OnlineBudgetControllerError(
                            "semantic probe component quote is malformed"
                        )
                    current[str(component)] = int(
                        quote.get("source_budget_bytes") or 0
                    )
                    target[str(component)] = int(
                        quote.get("target_budget_bytes") or 0
                    )
                if current == target or any(value <= 0 for value in target.values()):
                    raise OnlineBudgetControllerError(
                        "semantic probe target is not a positive byte move"
                    )
            else:
                current, target = target_from_public_quote(
                    row, arm=arm, candidate_id=target_id
                )
            semantic_episode_projection = _project_semantic_episode_movement(
                decision,
                gate=materialized_probe_gate,
                current_budget_bytes=current,
                target_budget_bytes=target,
                materialized_pressure_response=probe_active,
            )
            if semantic_episode_projection is not None:
                decisions[-1] = {
                    **decisions[-1],
                    "semantic_episode_movement": semantic_episode_projection,
                }
                if not semantic_episode_projection["admitted"]:
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": (
                            "SEMANTIC_EPISODE_MOVEMENT_CAP_REACHED"
                        ),
                    }
                    policy.mark_action_rejected()
                    continue
            option_probe = None
            if (
                unrealized_may_call_probe_lease is not None
                and not decision.service_feasibility_recovery
            ):
                target_projection = next(
                    (
                        projection
                        for projection in (
                            (backpressure_admission or {}).get(
                                "candidate_projections"
                            )
                            or ()
                        )
                        if projection.get("candidate_id") == target_id
                    ),
                    {},
                )
                target_interval = target_projection.get(
                    "continuation_priority_alignment"
                ) or {}
                option_probe = unrealized_may_call_probe_lease.observe(
                    frontier=row["frontier"],
                    source_budget_bytes=current,
                    target_budget_bytes=target,
                    source_reserve_bytes=_candidate_reserve_bytes(
                        expected, str(decision.incumbent_candidate_id)
                    ),
                    target_reserve_bytes=_candidate_reserve_bytes(
                        expected, target_id
                    ),
                    action_candidate_present=True,
                    incumbent_service_safe=_incumbent_publicly_service_safe(
                        expected, arm=arm
                    ),
                    sourceward_robust_descent=(
                        target_interval.get("classification") == ROBUST_DESCENT
                    ),
                )
                decisions[-1] = {
                    **decisions[-1],
                    "unrealized_may_call_probe_lease": option_probe.to_mapping(),
                }
            if (
                lease_decision is not None
                and lease_decision.suppress_action
                and not decision.service_feasibility_recovery
            ):
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": "UNCHANGED_SEMANTIC_PHASE_LEASE",
                }
                continue
            if (
                route_epoch_decision is not None
                and route_epoch_decision.suppress_action
                and not decision.service_feasibility_recovery
            ):
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": "UNCHANGED_ROUTE_PRESSURE_EPOCH_LEASE",
                }
                continue
            recovery_override_matches_target = bool(
                recovery_candidate is not None
                and recovery_override_amortized
                and recovery_candidate == target_id
                and isinstance(recovery_override, Mapping)
                and recovery_override.get("candidate_id") == target_id
            )
            if (
                option_probe is not None
                and option_probe.suppress_action
                and not recovery_override_matches_target
            ):
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": (
                        "UNREALIZED_MAY_CALL_SOURCE_PROBE_LEASE"
                    ),
                }
                continue
            if option_probe is not None and option_probe.suppress_action:
                decisions[-1] = {
                    **decisions[-1],
                    "semantic_recovery_override_bypassed_probe_lease": {
                        "candidate_id": target_id,
                        "reason": "REALIZED_RETURN_RECOVERY_OBJECTIVE",
                        "component_native_state_used": False,
                        "component_type_used": False,
                        "page_count_used": False,
                    },
                }

            if set(current) != component_domain:
                raise OnlineBudgetControllerError(
                    "public quote component domain differs from deployment"
                )
            loan_projection = None
            if loan_ledger is not None and not decision.service_feasibility_recovery:
                loan_projection = loan_ledger.preview(target)
                decisions[-1] = {
                    **decisions[-1],
                    "semantic_loan_projection": loan_projection.to_mapping(),
                }
                if (
                    loan_projection.outstanding_loan_bytes
                    > int(diagnostic_semantic_loan_cap_bytes or 0)
                ):
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": (
                            "SEMANTIC_LOAN_ADMISSION_INVARIANT_VIOLATION"
                        ),
                    }
                    policy.mark_action_rejected()
                    continue
            flow_decision = None
            if flow_guard is not None and not decision.service_feasibility_recovery:
                frontier = row.get("frontier")
                if not isinstance(frontier, Mapping):
                    raise OnlineBudgetControllerError(
                        "semantic flow guard requires a public frontier"
                    )
                flow_decision = flow_guard.observe(
                    frontier=frontier,
                    source_budgets=current,
                    target_budgets=target,
                    incumbent_service_safe=_incumbent_publicly_service_safe(
                        expected, arm=arm
                    ),
                )
                decisions[-1] = {
                    **decisions[-1],
                    "semantic_flow_guard": flow_decision.to_mapping(),
                }
                if flow_decision.suppress_action:
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": "SEMANTIC_FLOW_OPPOSITION",
                    }
                    policy.mark_action_rejected()
                    continue

            # An exact CMM binding is an action-grade operation: for a radix
            # cache it may scan the full eviction frontier in the inference
            # scheduler. Do not repeat that scan every semantic cut after the
            # same source/target vector has already been rejected. A changed
            # vector naturally gets a new key; an empty donor re-arms early;
            # and a component-declared service-liveness recovery always
            # bypasses this optimization-only backoff.
            binding_key = (
                tuple(sorted((str(k), int(v)) for k, v in current.items())),
                tuple(sorted((str(k), int(v)) for k, v in target.items())),
            )
            cached_binding_failure = binding_infeasibility_cache.get(binding_key)
            if (
                cached_binding_failure is not None
                and not decision.service_feasibility_recovery
            ):
                age_s = max(
                    0.0,
                    time.monotonic()
                    - float(cached_binding_failure["observed_at_monotonic"]),
                )
                donors = tuple(
                    component
                    for component in current
                    if int(target[component]) < int(current[component])
                )
                serving_rows = row.get("serving_info") or {}
                progress_retry = _binding_progress_retry_audit(
                    cached_failure=cached_binding_failure,
                    serving_info=serving_rows,
                    donor_component_ids=donors,
                    age_seconds=age_s,
                    minimum_progress_age_seconds=(
                        infeasible_binding_progress_retry_seconds
                    ),
                    minimum_donor_completions=(
                        infeasible_binding_progress_retry_completions
                    ),
                )
                if (
                    age_s < float(infeasible_binding_backoff_seconds)
                    and not bool(progress_retry["rearm"])
                ):
                    binding_backoff_suppression_count += 1
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": "CMM_BINDING_INFEASIBILITY_BACKOFF",
                        "binding_infeasibility_backoff": {
                            "age_seconds": age_s,
                            "maximum_age_seconds": float(
                                infeasible_binding_backoff_seconds
                            ),
                            **progress_retry,
                            "prior_error": cached_binding_failure.get("error"),
                        },
                    }
                    policy.mark_action_rejected()
                    continue
                decisions[-1] = {
                    **decisions[-1],
                    "binding_infeasibility_retry": {
                        **progress_retry,
                        "maximum_age_seconds": float(
                            infeasible_binding_backoff_seconds
                        ),
                        "maximum_backoff_expired": bool(
                            age_s >= float(infeasible_binding_backoff_seconds)
                        ),
                    },
                }
                binding_infeasibility_cache.pop(binding_key, None)

            identity = semantic_identity(row, run_id)
            evidence_ns = int(
                row.get("finished_at_monotonic_ns")
                or row["captured_at_monotonic_ns"]
            )
            latest = journal.latest() if journal is not None else None
            generation = (
                read_semantic_generation(generation_beacon_path)
                if semantic_input_enabled
                else None
            )
            if not semantic_input_enabled:
                semantic_allowed = True
                authorized_semantic_generation = 0
                semantic_authorization = {
                    "schema_version": "ame.os-only-byte-move-authorization.v1",
                    "allowed": True,
                    "mode": "PHYSICAL_CUT_NO_AMS_INPUT",
                    "component_native_state_used": False,
                }
            elif decision.service_feasibility_recovery:
                semantic_allowed = True
                authorized_semantic_generation = int(identity["generation"])
                semantic_authorization = {
                    "schema_version": "ame.liveness-byte-move-authorization.v1",
                    "allowed": True,
                    "mode": "SERVICE_FEASIBILITY_DOMINATES_RETENTION",
                    "component_native_state_used": False,
                }
            else:
                (
                    semantic_allowed,
                    semantic_authorization,
                    authorized_semantic_generation,
                ) = _authorize_semantic_byte_move(
                    identity,
                    latest,
                    generation,
                    evidence_monotonic_ns=evidence_ns,
                    now_monotonic_ns=time.monotonic_ns(),
                    stable_cut_count=decision.stable_cut_count,
                    required_stable_cuts=decision.required_stable_cuts,
                    maximum_lease_seconds=(
                        maximum_semantic_action_lease_seconds
                    ),
                    semantic_veto=decision.semantic_veto,
                    current_budget_bytes=current,
                    target_budget_bytes=target,
                )
            decisions[-1] = {
                **decisions[-1],
                "semantic_authorization_before_binding": (
                    semantic_authorization
                ),
            }
            if not semantic_allowed:
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": "SEMANTIC_EPOCH_STALE_BEFORE_BINDING",
                }
                continue
            if event_treatment is not None:
                event_decision = event_treatment.observe(expected, os_decision=decision)
                decisions[-1] = {
                    **decisions[-1],
                    "semantic_event_decision": event_decision.to_mapping(),
                }
                if (
                    event_decision.suppress_os_action
                    and not decision.service_feasibility_recovery
                ):
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": "FIRST_SEMANTIC_VETO_HOLD",
                    }
                    continue
            reserve = pool_bytes - sum(target.values())
            desired_target_id = target_id
            desired_target = dict(target)
            projected_action_benefit_certificate = None
            component_action_progress_certificates = None
            projected_action = None
            waiting_debt_batching_certificate = None
            projected_improvement_is_probe_credit = bool(
                decision.confidence_status
                == "SEMANTIC_MATERIALIZED_PRESSURE_RESPONSE"
            )
            adapter = KVCachedRuntimeAdapter(
                component_bindings,
                semantic_epoch=authorized_semantic_generation,
                # Donor-first convergence now includes physical unmapping,
                # which can legitimately outlive one control interval under
                # pressure.  Keep the command single-flight while allowing a
                # bounded evacuation rather than declaring a false failure.
                terminal_timeout_s=120.0,
                capture_timeout_s=30.0,
                capture_id_prefix=f"{run_id}:recede:{tick}",
            )
            reclaim_intent_lease_seconds = max(
                45.0, 3.0 * control_interval_seconds
            )
            reclaim_intents = adapter.stage_reclaim_intents(
                source_budgets=current,
                target_budgets=target,
                decision_id=f"{run_id}:recede:{tick}:drain",
                lease_seconds=reclaim_intent_lease_seconds,
            )
            pending_reclaim_transition = {
                "direction": _byte_direction(current, target),
                "source_budgets": dict(current),
                "target_budgets": dict(target),
                "semantic_epoch": int(authorized_semantic_generation),
                "authorized_tick": tick,
                "lease_seconds": reclaim_intent_lease_seconds,
                "refresh_after": (
                    time.monotonic() + reclaim_intent_lease_seconds / 2.0
                ),
                "refresh_count": 0,
            }
            decisions[-1] = {
                **decisions[-1],
                "cmm_reclaim_intents": [
                    {
                        "component_instance_id": row[
                            "component_instance_id"
                        ],
                        "active": bool(row["active"]),
                        "target_budget_bytes": row[
                            "target_budget_bytes"
                        ],
                        "expires_at_monotonic_ns": row[
                            "expires_at_monotonic_ns"
                        ],
                        "physical_budget_changed": False,
                    }
                    for row in reclaim_intents
                ],
                "reclaim_intent_policy": (
                    "LEASED_CMM_ADMISSION_DRAIN_BEFORE_BYTE_TRANSFER"
                ),
            }
            stamps = adapter.capture_state(target)
            # A desired large move can be directionally correct while the
            # donor cannot release the whole amount at this exact cut.  The
            # CMM reports only a closed reclaim envelope; project that onto the
            # farthest same-direction byte vector and then request a second,
            # target-specific exact stamp.  This avoids both one-page stepping
            # and the former 300-second freeze after a partially feasible move.
            projected_target, physical_projection = (
                _maximal_reclaimable_projection(
                    desired_target_id=desired_target_id,
                    current_budgets=current,
                    desired_budgets=desired_target,
                    allocation_unit_bytes=allocation_unit_bytes,
                    pool_budget_bytes=pool_bytes,
                    stamps=stamps,
                )
            )
            if projected_target is not None:
                target = {
                    str(component): int(budget)
                    for component, budget in projected_target["budgets"].items()
                }
                # The sidecar independently observes this committed public
                # vector and must give it the same state-machine identity on
                # the following cut.  Do not retain the proposal-local
                # projection label, which the pre-action lattice cannot know.
                target_id = runtime_incumbent_candidate_id(target)
                reserve = int(projected_target["reserve_bytes"])
                decisions[-1] = {
                    **decisions[-1],
                    "physical_feasibility_projection": physical_projection,
                    "desired_action_candidate_id": desired_target_id,
                    "action_candidate_id": target_id,
                }
            # A pressure response carries bounded exploration credit rather
            # than a measured candidate delta.  Whether binding projected the
            # target or the candidate happened to be exactly actionable, the
            # move must cross a receiver-lowered service breakpoint.  This
            # prevents byte-only actions that cannot admit additional work.
            if projected_target is not None or projected_improvement_is_probe_credit:
                progress_certificates = adapter.certify_action_progress(
                    source_budgets=current,
                    target_budgets=target,
                    state_stamps=stamps,
                )
                breakpoint_values = tuple(
                    certificate.material_service_breakpoint_crossed
                    for certificate in progress_certificates
                )
                if (
                    projected_improvement_is_probe_credit
                    and any(value is False for value in breakpoint_values)
                    and materialized_probe_gate is not None
                    and semantic_probe is not None
                ):
                    sub_breakpoint_progress = tuple(
                        float(progress)
                        for certificate in progress_certificates
                        if certificate.material_service_breakpoint_crossed
                        is False
                        for progress in (
                            certificate.next_service_breakpoint_progress_fraction,
                        )
                        if progress is not None and 0.0 < float(progress) < 1.0
                    )
                    waiting_debt_batching_certificate = (
                        certify_waiting_debt_batched_action(
                            observed_waiting_seconds=(
                                materialized_probe_gate
                                .observed_waiting_seconds
                            ),
                            accumulated_waiting_debt_root_seconds=(
                                materialized_probe_gate
                                .waiting_debt_root_seconds
                            ),
                            receiver_weighted_waiting_mass=(
                                semantic_probe_receiver_waiting_mass
                            ),
                            global_active_mass=max(
                                semantic_probe_global_active_mass,
                                semantic_probe_receiver_waiting_mass,
                            ),
                            next_service_breakpoint_progress_fraction=(
                                min(sub_breakpoint_progress)
                                if sub_breakpoint_progress
                                else None
                            ),
                            transition_upper_seconds=(
                                decision.transition_upper_seconds
                            ),
                            service_feasible=all(
                                certificate.service_feasible
                                for certificate in progress_certificates
                            ),
                        )
                    )
                projected_action = certify_projected_expected_cost_action(
                    desired_improvement_seconds=(
                        max(
                            _arm_candidate_improvement_seconds(
                                expected,
                                arm=arm,
                                candidate_id=desired_target_id,
                            ),
                            (
                                recovery_effective_improvement_seconds
                                if recovery_override_matches_target
                                else 0.0
                            ),
                        )
                    ),
                    desired_movement_bytes=budget_transport_bytes(
                        current, desired_target
                    ),
                    projected_movement_bytes=budget_transport_bytes(
                        current, target
                    ),
                    transition_upper_seconds=(
                        decision.transition_upper_seconds
                    ),
                    material_service_breakpoint_required=(
                        projected_improvement_is_probe_credit
                        or any(
                            value is not None for value in breakpoint_values
                        )
                    ),
                    material_service_breakpoint_crossed=(
                        False
                        if any(value is False for value in breakpoint_values)
                        else True
                        if any(value is True for value in breakpoint_values)
                        else None
                    ),
                    service_feasible=all(
                        certificate.service_feasible
                        for certificate in progress_certificates
                    ),
                    expected_improvement_is_probe_credit=(
                        projected_improvement_is_probe_credit
                    ),
                    waiting_debt_batching_certificate=(
                        waiting_debt_batching_certificate
                    ),
                )
                projected_action_benefit_certificate = (
                    projected_action.to_mapping()
                )
                component_action_progress_certificates = [
                    certificate.to_public_mapping()
                    for certificate in progress_certificates
                ]
                decisions[-1] = {
                    **decisions[-1],
                    "projected_action_benefit_certificate": (
                        projected_action_benefit_certificate
                    ),
                    "component_action_progress_certificates": (
                        component_action_progress_certificates
                    ),
                }
                if not projected_action.authorized:
                    if (
                        projected_improvement_is_probe_credit
                        and projected_action
                        .material_service_breakpoint_crossed
                        is False
                    ):
                        projection_limited = projected_target is not None
                        # A CMM reclaim projection means that the donor, not
                        # the policy radius, bounded this action-time target.
                        # Increasing the radius cannot change the realized
                        # vector at this physical cut; wait for the reclaim
                        # envelope to advance.  Geometric expansion is useful
                        # only when the complete radius itself was actionable
                        # and still failed to cross a receiver breakpoint.
                        decisions[-1] = {
                            **decisions[-1],
                            "service_breakpoint_search": (
                                _service_breakpoint_search_feedback(
                                    gate=materialized_probe_gate,
                                    current_budget_bytes=current,
                                    target_budget_bytes=target,
                                    projection_limited=projection_limited,
                                )
                            ),
                        }
                    # This is an action-benefit HOLD, not a failed physical
                    # binding.  Caching it under the binding backoff used to
                    # suppress fresh CMM progress certificates for up to 300
                    # seconds, so neither a newly reclaimable donor nor
                    # accumulated waiting debt could re-evaluate the move.
                    # Only the exact revalidation failure below belongs in
                    # ``binding_infeasibility_cache``.
                    decisions[-1] = {
                        **decisions[-1],
                        "action_suppressed": projected_action.status,
                    }
                    policy.mark_action_rejected()
                    continue
            if projected_target is not None:
                adapter = KVCachedRuntimeAdapter(
                    component_bindings,
                    semantic_epoch=authorized_semantic_generation,
                    terminal_timeout_s=120.0,
                    capture_timeout_s=30.0,
                    capture_id_prefix=f"{run_id}:recede:{tick}:projected",
                )
                stamps = adapter.capture_state(target)
            execution_binding_key = (
                tuple(sorted((str(k), int(v)) for k, v in current.items())),
                tuple(sorted((str(k), int(v)) for k, v in target.items())),
            )
            latest = journal.latest() if journal is not None else None
            generation = (
                read_semantic_generation(generation_beacon_path)
                if semantic_input_enabled
                else None
            )
            if not semantic_input_enabled:
                semantic_allowed = True
                authorized_semantic_generation = 0
                semantic_authorization = {
                    "schema_version": "ame.os-only-byte-move-authorization.v1",
                    "allowed": True,
                    "mode": "PHYSICAL_CUT_NO_AMS_INPUT",
                    "component_native_state_used": False,
                }
            elif decision.service_feasibility_recovery:
                semantic_allowed = True
                authorized_semantic_generation = int(identity["generation"])
                semantic_authorization = {
                    "schema_version": "ame.liveness-byte-move-authorization.v1",
                    "allowed": True,
                    "mode": "SERVICE_FEASIBILITY_DOMINATES_RETENTION",
                    "component_native_state_used": False,
                }
            else:
                (
                    semantic_allowed,
                    semantic_authorization,
                    authorized_semantic_generation,
                ) = _authorize_semantic_byte_move(
                    identity,
                    latest,
                    generation,
                    evidence_monotonic_ns=evidence_ns,
                    now_monotonic_ns=time.monotonic_ns(),
                    stable_cut_count=decision.stable_cut_count,
                    required_stable_cuts=decision.required_stable_cuts,
                    maximum_lease_seconds=(
                        maximum_semantic_action_lease_seconds
                    ),
                    semantic_veto=decision.semantic_veto,
                    current_budget_bytes=current,
                    target_budget_bytes=target,
                )
            decisions[-1] = {
                **decisions[-1],
                "semantic_authorization_after_binding": (
                    semantic_authorization
                ),
            }
            if not semantic_allowed:
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": "SEMANTIC_EPOCH_DRIFT_DURING_BINDING",
                }
                continue
            # Capture itself is semantic-epoch agnostic.  Bind the commands to
            # the newest cut that actually authorized this move.
            adapter.semantic_epoch = authorized_semantic_generation
            binding, binding_error = _compile_revalidated_binding(
                projected_candidate={
                    "candidate_id": target_id,
                    "budgets": target,
                    "reserve_bytes": reserve,
                },
                current_budgets=current,
                pool_budget_bytes=pool_bytes,
                transition_bindings=bind_kvcached_transitions(stamps, target),
            )
            if binding is None:
                failed_donors = tuple(
                    component
                    for component in current
                    if int(target[component]) < int(current[component])
                )
                failure = {
                    "observed_at_monotonic": time.monotonic(),
                    "error": binding_error,
                    "tick": tick,
                    "donor_serving_progress": (
                        _public_serving_progress_snapshot(
                            row.get("serving_info"), list(failed_donors)
                        )
                    ),
                }
                # Suppress both the desired large target and the exact
                # downshift that failed, otherwise the next cut would pay the
                # same pair of radix scans again.
                binding_infeasibility_cache[binding_key] = failure
                binding_infeasibility_cache[execution_binding_key] = failure
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": "TARGET_NO_LONGER_EXACT_AT_BINDING",
                    "binding_revalidation_error": binding_error,
                }
                policy.mark_action_rejected()
                continue
            if not runtime_pool_journal_path.is_file():
                initialize_runtime_pool(
                    runtime_pool_journal_path,
                    pool_id=f"online-gmm:{run_id}",
                    pool_budget_bytes=pool_bytes,
                    component_budgets=current,
                    reserve_bytes=pool_bytes - sum(current.values()),
                )
            else:
                pool = read_runtime_pool(runtime_pool_journal_path, require_active=True)
                if dict(pool.component_budgets or ()) != current:
                    raise OnlineBudgetControllerError(
                        "runtime pool incumbent differs from selected quote"
                    )
            action_started_ns = time.monotonic_ns()
            terminal = execute_journaled_runtime_transaction(
                pool_journal_path=runtime_pool_journal_path,
                transaction=binding.transaction,
                adapter=adapter,
                decision_id=f"{run_id}:recede:{len(actions) + 1}:{target_id}",
                refresh_donor_preview_on_state_drift=True,
            )
            action_finished_ns = time.monotonic_ns()
            component_status = str(
                (terminal.get("component_terminal") or {}).get("terminal_status")
            )
            if _is_safe_pre_actuation_rejection(terminal):
                component_terminal = terminal.get("component_terminal") or {}
                rejection = {
                    "tick": tick,
                    "source_candidate_id": decision.incumbent_candidate_id,
                    "target_candidate_id": target_id,
                    "transaction_digest": binding.transaction.transaction_digest,
                    "terminal_status": component_status,
                    "budget_command_count": int(
                        component_terminal.get("budget_command_count", -1)
                    ),
                    "error": component_terminal.get("error"),
                    "resolved_pool_status": (
                        terminal.get("resolved_pool_state") or {}
                    ).get("status"),
                    "safe_to_retry_from_fresh_cut": True,
                }
                pre_actuation_rejections.append(rejection)
                decisions[-1] = {
                    **decisions[-1],
                    "action_suppressed": (
                        "TARGET_DRIFTED_BEFORE_ANY_COMPONENT_ACTUATION"
                    ),
                    "pre_actuation_rejection": rejection,
                }
                policy.mark_action_rejected()
                continue
            action = {
                "action_index": len(actions) + 1,
                "tick": tick,
                "source_candidate_id": decision.incumbent_candidate_id,
                "global_preferred_candidate_id": (
                    decision.global_preferred_candidate_id
                ),
                "target_candidate_id": target_id,
                "source_budgets": current,
                "target_budgets": target,
                "target_reserve_bytes": reserve,
                "expected_improvement_seconds": (decision.expected_improvement_seconds),
                "confidence_status": decision.confidence_status,
                "transaction_digest": binding.transaction.transaction_digest,
                "started_at_monotonic_ns": action_started_ns,
                "finished_at_monotonic_ns": action_finished_ns,
                "wall_seconds": (action_finished_ns - action_started_ns) / 1e9,
                "component_resize_timings": (
                    _public_component_resize_timings(terminal)
                ),
                "component_terminal_status": component_status,
                "component_terminal_error": (
                    terminal.get("component_terminal") or {}
                ).get("error"),
                "resolved_pool_status": (terminal.get("resolved_pool_state") or {}).get(
                    "status"
                ),
                "component_private_binding_not_policy_input": True,
            }
            if probe_active and semantic_probe is not None:
                action["semantic_materialized_pressure_probe"] = (
                    semantic_probe.to_mapping()
                )
                action["expected_improvement_is_probe_credit"] = True
            if projected_target is not None:
                action["physical_feasibility_projection"] = physical_projection
                action["desired_target_candidate_id"] = desired_target_id
            if projected_action_benefit_certificate is not None:
                action["projected_action_benefit_certificate"] = (
                    projected_action_benefit_certificate
                )
                action["component_action_progress_certificates"] = (
                    component_action_progress_certificates
                )
            if pl_only_materialized_backlog_gate is not None:
                action["pl_only_materialized_backlog_gate"] = (
                    pl_only_materialized_backlog_gate
                )
            if semantic_episode_projection is not None:
                action["semantic_episode_movement"] = (
                    semantic_episode_projection
                )
            if materialized_probe_gate is not None:
                # Preserve the search evidence that selected this action.
                # ``mark_action`` resets the next-action radius after commit,
                # so the pre-action snapshot is the durable audit of any
                # CMM-certified breakpoint misses and geometric expansions.
                action["materialized_pressure_episode_before_action"] = (
                    materialized_probe_gate.to_mapping()
                )
            actions.append(action)
            if (
                component_status != "TRANSACTION_CONVERGED"
                or action["resolved_pool_status"] != ACTIVE
            ):
                return report(status="ACTION_FAILED", valid=False)
            pending_reclaim_transition = None
            # Every cached rejection was bound to the old global source
            # vector. A committed transaction establishes a new capability
            # epoch and invalidates those negative observations.
            binding_infeasibility_cache.clear()
            policy.mark_action_committed(
                target_candidate_id=target_id,
                finished_at_monotonic_ns=action_finished_ns,
                target_budget_bytes=target,
            )
            post_actuation_evidence_gate.mark_action(
                action_id=(
                    f"{run_id}:recede:{action['action_index']}:{target_id}"
                ),
                source_budget_bytes=current,
                target_budget_bytes=target,
                serving_info=row.get("serving_info"),
                finished_at_monotonic_ns=action_finished_ns,
            )
            action["post_actuation_evidence_after_commit"] = (
                post_actuation_evidence_gate.to_mapping()
            )
            if materialized_probe_gate is not None:
                if probe_active and semantic_probe is not None:
                    materialized_probe_gate.mark_action(
                        direction=semantic_probe.direction_vector,
                        movement_bytes=budget_transport_bytes(current, target),
                    )
                    if (
                        projected_action is not None
                        and projected_action.material_service_breakpoint_crossed
                        is True
                    ):
                        materialized_probe_gate.mark_material_service_progress()
                    action["materialized_pressure_episode_after_commit"] = (
                        materialized_probe_gate.to_mapping()
                    )
                elif semantic_episode_projection is not None:
                    episode_direction = tuple(
                        (str(item["component_id"]), int(item["sign"]))
                        for item in semantic_episode_projection["direction"]
                    )
                    # The same closed quote may already have been observed by
                    # the fallback probe in the opposite direction.  A second
                    # ``observe`` at this tick is intentionally idempotent and
                    # therefore cannot rebind the episode.  This action has a
                    # separate PL authorization certificate, so after its
                    # physical transaction converges, charge the actual byte
                    # direction and start a fresh directional ledger if
                    # needed.  Direction churn is a HOLD/rebind event, never a
                    # reason to terminate the online controller.
                    episode_rebound = (
                        materialized_probe_gate.mark_independently_authorized_action(
                            direction=episode_direction,
                            movement_bytes=int(
                                semantic_episode_projection["movement_bytes"]
                            ),
                        )
                    )
                    action[
                        "semantic_episode_direction_rebound_after_commit"
                    ] = (
                        episode_rebound
                    )
                    action["materialized_pressure_episode_after_commit"] = (
                        materialized_probe_gate.to_mapping()
                    )
                else:
                    materialized_probe_gate.reset()
            if phase_lease is not None and lease_decision is not None:
                phase_lease.mark_action_committed(
                    phase_digest=lease_decision.phase_digest
                )
            if route_epoch_lease is not None and route_epoch_decision is not None:
                route_epoch_lease.mark_action_committed(
                    route_epoch_digest=(
                        route_epoch_decision.route_epoch_digest
                    )
                )
            if unrealized_may_call_probe_lease is not None and option_probe is not None:
                unrealized_may_call_probe_lease.mark_action_committed(
                    decision=option_probe
                )
            if flow_guard is not None:
                flow_guard.mark_action_committed(frontier=row["frontier"])
            if loan_ledger is not None and loan_projection is not None:
                loan_ledger.commit(loan_projection)
            if maximum_actions is not None and len(actions) >= maximum_actions:
                return report(status="MAXIMUM_ACTIONS_CONVERGED", valid=True)
            if loan_ledger is not None:
                # Every row in the currently loaded sidecar snapshot was cut
                # before this transaction committed.  Do not reinterpret its
                # old incumbent against the newly committed ledger state.
                seen_ticks.update(
                    int(item["tick"])
                    for item in sidecar.get("decisions") or ()
                    if isinstance(item, Mapping)
                    and isinstance(item.get("tick"), int)
                )
                break
        finish_gmm_decision_timing()
        report(status="WAITING_FOR_ACTION", valid=None)
        time.sleep(poll_interval_s)
    return report(status="TIMED_OUT_BEFORE_MAXIMUM_ACTIONS", valid=False)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--sidecar-output", type=Path, required=True)
    parser.add_argument("--semantic-journal", type=Path, required=True)
    parser.add_argument("--generation-beacon", type=Path, required=True)
    parser.add_argument("--runtime-pool-journal", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--arm", default="OURS_OS")
    parser.add_argument(
        "--os-only",
        action="store_true",
        help="authorize actions from physical/serving cuts without AMS",
    )
    parser.add_argument(
        "--semantic-event-treatment",
        choices=("NONE", "TAKE", "HOLD"),
        default="NONE",
    )
    parser.add_argument("--required-stable-cuts", type=int, default=2)
    parser.add_argument("--minimum-dwell-seconds", type=float, default=10.0)
    parser.add_argument("--transition-mean-seconds", type=float, default=0.05)
    parser.add_argument("--maximum-evidence-gap-seconds", type=float, default=5.0)
    parser.add_argument(
        "--maximum-semantic-action-lease-seconds",
        type=float,
        default=0.0,
    )
    parser.add_argument(
        "--action-projection",
        choices=(
            DIRECT_FEASIBLE_GLOBAL_TARGET,
            MINIMUM_BYTE_DESCENT_STEP,
            CONFIDENCE_BOUNDED_BYTE_PROBE,
        ),
        default=DIRECT_FEASIBLE_GLOBAL_TARGET,
    )
    parser.add_argument(
        "--full-action-rule",
        choices=(
            FULL_GLOBAL_MINIMIZER,
            OS_SANCTIONED_SEMANTIC_GUARD,
            OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT,
            OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
            OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT,
        ),
        default=FULL_GLOBAL_MINIMIZER,
    )
    parser.add_argument("--semantic-phase-lease", action="store_true")
    parser.add_argument("--semantic-route-epoch-lease", action="store_true")
    parser.add_argument("--semantic-flow-guard", action="store_true")
    parser.add_argument("--semantic-backpressure-admission", action="store_true")
    parser.add_argument(
        "--semantic-backpressure-priority-model",
        choices=(
            ROUTE_EDGE_ONLY,
            MATERIALIZED_REMAINING_ROUTE,
            CONTINUATION_ALTERNATIVE_INTERVAL,
        ),
        default=ROUTE_EDGE_ONLY,
    )
    parser.add_argument(
        "--minimum-component-budget-gib",
        type=float,
        default=8.0,
        help="public component admission floor used by the bounded probe",
    )
    parser.add_argument(
        "--maximum-probe-actions-per-direction",
        type=int,
        default=1,
        help=(
            "bound semantic liveness probes in one persistent direction; "
            "these probes are not measured OS improvements"
        ),
    )
    parser.add_argument(
        "--maximum-probe-movement-bytes",
        type=int,
        default=None,
        help="optional cumulative byte cap for probes in one direction",
    )
    parser.add_argument(
        "--probe-rearm-after-idle-cuts",
        type=int,
        default=None,
        help=(
            "re-arm a cumulative probe episode after this many usable public "
            "cuts without an aligned candidate"
        ),
    )
    parser.add_argument(
        "--persistent-pressure-extension-after-cuts",
        type=int,
        default=None,
        help=(
            "extend an exhausted directional trust region only after this "
            "many PL-aligned cuts with persistent receiver backlog and no "
            "public donor backlog"
        ),
    )
    parser.add_argument(
        "--persistent-pressure-extension-bytes",
        type=int,
        default=None,
        help="bytes granted by each audited persistent-pressure extension",
    )
    parser.add_argument(
        "--maximum-persistent-pressure-extensions-per-direction",
        type=int,
        default=0,
        help="maximum second-tranche extensions in one public direction",
    )
    parser.add_argument(
        "--maximum-protected-shrink-fraction",
        type=float,
        default=0.0,
        help=(
            "component-neutral per-action trust region for protected donor "
            "budgets during a materialized pressure response"
        ),
    )
    parser.add_argument(
        "--minimum-probe-active-root-count",
        type=int,
        default=0,
        help=(
            "startup guard for the component-opaque pressure fallback; "
            "zero disables it"
        ),
    )
    parser.add_argument(
        "--minimum-materialized-pending-imbalance",
        type=int,
        default=4,
        help=(
            "minimum public pending-count difference that enables a batched "
            "PL pressure response on an otherwise uncertain cost surface"
        ),
    )
    parser.add_argument("--semantic-program-effects", type=Path)
    parser.add_argument("--censored-donor-protection", action="store_true")
    parser.add_argument(
        "--semantic-flow-reference-policy",
        choices=(
            LAST_COMMITTED_PLACEMENT,
            LATEST_NONZERO_SEMANTIC_TRANSITION,
        ),
        default=LAST_COMMITTED_PLACEMENT,
    )
    parser.add_argument(
        "--semantic-flow-require-directional-evidence",
        action="store_true",
    )
    parser.add_argument(
        "--semantic-flow-minimum-transition-mass",
        type=float,
        default=0.0,
    )
    parser.add_argument("--diagnostic-semantic-loan-cap-bytes", type=int)
    parser.add_argument(
        "--maximum-actions",
        type=int,
        default=2,
        help="positive safety cap; use 0 with --workload-result for no cap",
    )
    parser.add_argument("--workload-result", type=Path)
    parser.add_argument("--timeout-s", type=float, default=1800.0)
    parser.add_argument("--poll-interval-s", type=float, default=0.1)
    parser.add_argument(
        "--control-interval-s",
        type=float,
        default=10.0,
        help=(
            "closed-quote interval used to convert stable public cuts into "
            "waiting debt"
        ),
    )
    parser.add_argument(
        "--infeasible-binding-backoff-s",
        type=float,
        default=300.0,
        help=(
            "maximum retry interval for the same action-grade CMM target "
            "after an exact physical rejection"
        ),
    )
    parser.add_argument(
        "--infeasible-binding-progress-retry-s",
        type=float,
        default=30.0,
        help=(
            "minimum interval before public donor completion progress may "
            "re-arm an exact CMM binding"
        ),
    )
    parser.add_argument(
        "--infeasible-binding-progress-retry-completions",
        type=int,
        default=8,
        help=(
            "new donor completions required to re-arm an exact CMM binding "
            "before the maximum backoff expires"
        ),
    )
    args = parser.parse_args()
    result = control(
        contract_path=args.contract.resolve(),
        mode=args.mode,
        run_id=args.run_id,
        sidecar_output=args.sidecar_output.resolve(),
        semantic_journal_path=args.semantic_journal.resolve(),
        generation_beacon_path=args.generation_beacon.resolve(),
        runtime_pool_journal_path=args.runtime_pool_journal.resolve(),
        output=args.output.resolve(),
        arm=args.arm,
        semantic_event_treatment=args.semantic_event_treatment,
        required_stable_cuts=args.required_stable_cuts,
        minimum_dwell_seconds=args.minimum_dwell_seconds,
        transition_mean_seconds=args.transition_mean_seconds,
        maximum_evidence_gap_seconds=args.maximum_evidence_gap_seconds,
        maximum_semantic_action_lease_seconds=(
            args.maximum_semantic_action_lease_seconds
        ),
        action_projection=args.action_projection,
        full_action_rule=args.full_action_rule,
        semantic_phase_lease=args.semantic_phase_lease,
        semantic_route_epoch_lease=args.semantic_route_epoch_lease,
        semantic_flow_guard=args.semantic_flow_guard,
        semantic_flow_reference_policy=args.semantic_flow_reference_policy,
        semantic_flow_require_directional_evidence=(
            args.semantic_flow_require_directional_evidence
        ),
        semantic_flow_minimum_transition_mass=(
            args.semantic_flow_minimum_transition_mass
        ),
        semantic_backpressure_admission=(
            args.semantic_backpressure_admission
        ),
        semantic_backpressure_priority_model=(
            args.semantic_backpressure_priority_model
        ),
        minimum_component_budget_bytes=int(
            args.minimum_component_budget_gib * (1024**3)
        ),
        maximum_probe_actions_per_direction=(
            args.maximum_probe_actions_per_direction
        ),
        maximum_probe_movement_bytes=args.maximum_probe_movement_bytes,
        probe_rearm_after_idle_cuts=args.probe_rearm_after_idle_cuts,
        persistent_pressure_extension_after_cuts=(
            args.persistent_pressure_extension_after_cuts
        ),
        persistent_pressure_extension_bytes=(
            args.persistent_pressure_extension_bytes
        ),
        max_persistent_pressure_extensions_per_direction=(
            args.maximum_persistent_pressure_extensions_per_direction
        ),
        maximum_protected_shrink_fraction=(
            args.maximum_protected_shrink_fraction
        ),
        minimum_probe_active_root_count=args.minimum_probe_active_root_count,
        minimum_materialized_pending_imbalance=(
            args.minimum_materialized_pending_imbalance
        ),
        semantic_program_effects_path=(
            None
            if args.semantic_program_effects is None
            else args.semantic_program_effects.resolve()
        ),
        censored_donor_protection=args.censored_donor_protection,
        diagnostic_semantic_loan_cap_bytes=(
            args.diagnostic_semantic_loan_cap_bytes
        ),
        maximum_actions=(None if args.maximum_actions == 0 else args.maximum_actions),
        workload_result_path=(
            args.workload_result.resolve() if args.workload_result is not None else None
        ),
        timeout_s=args.timeout_s,
        poll_interval_s=args.poll_interval_s,
        control_interval_seconds=args.control_interval_s,
        infeasible_binding_backoff_seconds=(
            args.infeasible_binding_backoff_s
        ),
        infeasible_binding_progress_retry_seconds=(
            args.infeasible_binding_progress_retry_s
        ),
        infeasible_binding_progress_retry_completions=(
            args.infeasible_binding_progress_retry_completions
        ),
        semantic_input_enabled=not args.os_only,
    )
    print(json.dumps({"output": str(args.output), "valid": result["valid"]}))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
