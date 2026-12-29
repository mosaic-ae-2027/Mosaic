"""Route-aware PL admission over a component-opaque OS candidate surface.

The OS objective prices currently visible service, recovery, and transitions.
AME contributes root-conserving MUST_RETURN and REALIZED_RETURN routing
relations.  For an edge ``source -> target``, a root still executing at the
source has at least two mandatory materialized stages remaining (source and
return target), while a root that has realized the return has one.  The
shortest-remaining-route priority is therefore ``upstream_mass / 2`` versus
``realized_downstream_mass``.  Candidate byte movement must agree with the
sign of that route-local pressure.  The divisor comes from the IR structure,
not a fitted seconds-to-semantics exchange rate.

The transformation filters dominated Full candidates before re-optimization.
It does not change feasibility, the Ours-OS surface, or component-private
management semantics.
"""

from __future__ import annotations

import copy
import math
from typing import Any, Mapping, Sequence

from ams.effects import ComponentMayCallEffect
from cmm.route_priority import (
    AMBIGUOUS_MINIMUM_BYTE_PROBE,
    ROBUST_DESCENT,
    ROBUST_OPPOSITION,
    align_candidate_bytes,
    compile_route_priority_intervals,
)


class SemanticBackpressureAdmissionError(ValueError):
    pass


class SemanticBackpressureQuoteUnavailable(SemanticBackpressureAdmissionError):
    """A causally transient absence of the closed public allocation surface.

    The quote producer and online controller advance independently.  Missing
    policy rows during one refresh therefore authorize a HOLD, whereas a
    malformed row remains a controller-fatal admission error.
    """


_COST_TIE_ABS_SECONDS = 1e-9
_SIGN_ABS_TOLERANCE = 1e-12
_RECOVERY_DEBT_TOLERANCE_SECONDS = 1e-9
_SEMANTIC_RECOVERY_OVERRIDE_MIN_TARGET_GROWTH_BYTES = 512 * 1024 * 1024
# A PL recovery exception must represent material replay work before it can
# override an OS-visible queue-direction veto. Tiny positive quote noise is
# not enough evidence to take capacity from a component with a real backlog.
_SEMANTIC_RECOVERY_OVERRIDE_MIN_MATERIAL_DEBT_SECONDS = 0.5
# Queue pressure is a service-safety signal, not a fitted objective.  A gap
# of two runnable requests sustained across a quote is already enough to make
# taking capacity from the busier component risky.  The previous gap of four
# admitted repeated q4 parentward moves while the child queue was already
# larger, creating avoidable oscillation and later starvation.
_PUBLIC_QUEUE_DIRECTION_GAP = 2.0
ROUTE_EDGE_ONLY = "ROUTE_EDGE_ONLY"
MATERIALIZED_REMAINING_ROUTE = "MATERIALIZED_REMAINING_ROUTE"
CONTINUATION_ALTERNATIVE_INTERVAL = "CONTINUATION_ALTERNATIVE_INTERVAL"
_PRIORITY_MODELS = {
    ROUTE_EDGE_ONLY,
    MATERIALIZED_REMAINING_ROUTE,
    CONTINUATION_ALTERNATIVE_INTERVAL,
}


def _finite_nonnegative(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticBackpressureAdmissionError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result < 0.0:
        raise SemanticBackpressureAdmissionError(
            f"{name} must be finite and nonnegative"
        )
    return result


def _candidate_budget_vector(
    component_quotes: Mapping[str, Any],
) -> tuple[dict[str, int], dict[str, int]]:
    if not isinstance(component_quotes, Mapping) or not component_quotes:
        raise SemanticBackpressureAdmissionError("candidate quote is empty")
    source = {}
    target = {}
    for component, raw_quote in component_quotes.items():
        if not isinstance(component, str) or not component:
            raise SemanticBackpressureAdmissionError("component id is invalid")
        if not isinstance(raw_quote, Mapping):
            raise SemanticBackpressureAdmissionError("component quote is malformed")
        raw_source = raw_quote.get("source_budget_bytes")
        raw_target = raw_quote.get("target_budget_bytes")
        if any(
            not isinstance(value, int)
            or isinstance(value, bool)
            or value <= 0
            for value in (raw_source, raw_target)
        ):
            raise SemanticBackpressureAdmissionError(
                "source and target budgets must be positive integer bytes"
            )
        source[component] = int(raw_source)
        target[component] = int(raw_target)
    return source, target


def _recovery_debt_upper(
    component_quotes: Mapping[str, Any], component: str
) -> float:
    """Read only the public, component-neutral recovery quote.

    This is deliberately a seconds-valued quote rather than a KV/cache field.
    It lets the GMM prevent a route source from borrowing the target's
    continuation-retention capacity once the CMM reports a non-zero recovery
    debt, without exposing how that debt was measured.
    """

    if not isinstance(component_quotes, Mapping):
        return 0.0
    interval = component_quotes.get("recovery_debt_interval")
    if isinstance(interval, Mapping):
        try:
            value = float(interval.get("upper", 0.0) or 0.0)
        except (TypeError, ValueError):
            value = 0.0
    else:
        # Live expected-cost quotes use the compact component quote schema.
        # Its recovery upper bound is the mean plus the reported uncertainty.
        try:
            value = float(component_quotes.get("recovery_mean_seconds", 0.0) or 0.0)
            value += float(
                component_quotes.get("recovery_uncertainty_seconds", 0.0) or 0.0
            )
        except (TypeError, ValueError):
            value = 0.0
    return value if math.isfinite(value) and value >= 0.0 else 0.0


def _semantic_recovery_objective_override(
    *,
    quote_arm: str,
    candidate: str,
    incumbent: str,
    source_budget: Mapping[str, int],
    target_budget: Mapping[str, int],
    candidate_quotes: Mapping[str, Any],
    incumbent_quotes: Mapping[str, Any],
    route_edges: Sequence[tuple[str, str]],
    realized_edge_mass: Mapping[tuple[str, str], float],
    queue_snapshot: Mapping[str, float] | None = None,
) -> Mapping[str, Any] | None:
    """Authorize a PL-backed return-target growth despite an OS queue veto.

    The normal queue gate is intentionally conservative: it prevents moving
    bytes away from a visibly backlogged component.  That gate is insufficient
    for an agent return edge, however, when the target's CMM has already
    reported positive recovery debt.  In that case a small target growth can
    avoid repeatedly reconstructing a parent continuation even while child
    requests are queued.

    This exception is deliberately narrow and remains component-neutral.  It
    is active only for ``OURS_FULL`` (the PL arm), requires a target growth on a
    published return edge, and requires positive incumbent public recovery
    debt.  The caller additionally rejects the exception when the same current
    PL cut robustly opposes the byte direction: recovery debt may refine an
    otherwise admissible direction, but must not contradict stronger
    materialized-route evidence.  Because the retention problem is discrete,
    a small budget increase may leave the quoted debt unchanged until the next
    complete scope fits.  If the donor is materially more backlogged than the
    receiver, however, the exception additionally requires at least one
    second of recovery debt; a tiny quote fluctuation must not repeatedly
    drain a busy component.  No cache type, model name, or private scope
    enters this decision.
    """

    if quote_arm != "OURS_FULL" or candidate == incumbent:
        return None
    if not isinstance(candidate_quotes, Mapping) or not isinstance(
        incumbent_quotes, Mapping
    ):
        return None
    target_reductions = []
    for _source, target in sorted(route_edges):
        if int(target_budget.get(target, 0)) <= int(source_budget.get(target, 0)):
            continue
        incumbent_debt = _recovery_debt_upper(
            incumbent_quotes.get(target, {}), target
        )
        candidate_debt = _recovery_debt_upper(
            candidate_quotes.get(target, {}), target
        )
        reduction = incumbent_debt - candidate_debt
        incumbent_quote = incumbent_quotes.get(target, {})
        incumbent_recovery_available = bool(
            isinstance(incumbent_quote, Mapping)
            and incumbent_quote.get("available") is True
            and incumbent_quote.get("recovery_mean_seconds") is not None
        )
        realized_return_mass = float(realized_edge_mass.get((_source, target), 0.0) or 0.0)
        positive_debt = incumbent_debt > _RECOVERY_DEBT_TOLERANCE_SECONDS
        donor_load = float((queue_snapshot or {}).get(_source, 0.0) or 0.0)
        receiver_load = float((queue_snapshot or {}).get(target, 0.0) or 0.0)
        queue_contradiction = (
            donor_load >= _PUBLIC_QUEUE_DIRECTION_GAP
            and receiver_load + _PUBLIC_QUEUE_DIRECTION_GAP < donor_load
        )
        material_debt = (
            incumbent_debt >= _SEMANTIC_RECOVERY_OVERRIDE_MIN_MATERIAL_DEBT_SECONDS
        )
        # A discretized quote can report identical recovery debt for adjacent
        # candidates.  Treating every such no-op as a PL authorization caused
        # the controller to walk q4/q4/q4 while paying a full resize
        # transaction each time.  Permit a zero-delta identification step
        # only when the debt is already material; otherwise wait for a quote
        # that certifies an actual public recovery reduction.
        meaningful_reduction = reduction > _RECOVERY_DEBT_TOLERANCE_SECONDS
        zero_reduction_is_material = material_debt
        quote_warming_after_return = (
            realized_return_mass > 0.0 and not incumbent_recovery_available
        )
        if (
            (positive_debt or quote_warming_after_return)
            and (
                meaningful_reduction
                or zero_reduction_is_material
                or quote_warming_after_return
            )
            and (not queue_contradiction or material_debt)
            and int(target_budget[target]) - int(source_budget[target])
            >= _SEMANTIC_RECOVERY_OVERRIDE_MIN_TARGET_GROWTH_BYTES
        ):
            target_reductions.append(
                {
                    "target_component_id": target,
                    "incumbent_recovery_upper_seconds": incumbent_debt,
                    "candidate_recovery_upper_seconds": candidate_debt,
                    "recovery_reduction_seconds": reduction,
                    "growth_threshold_bytes": _SEMANTIC_RECOVERY_OVERRIDE_MIN_TARGET_GROWTH_BYTES,
                    "realized_return_mass": realized_return_mass,
                    "recovery_quote_warming": quote_warming_after_return,
                    "queue_contradiction": queue_contradiction,
                    "material_debt_threshold_seconds": (
                        _SEMANTIC_RECOVERY_OVERRIDE_MIN_MATERIAL_DEBT_SECONDS
                    ),
                }
            )
    if not target_reductions:
        return None
    return {
        "applied": True,
        "reason": (
            "FULL_PL_RECOVERY_TARGET_GROWTH_REDUCES_PUBLIC_DEBT"
            if any(row.get("recovery_quote_warming") is not True for row in target_reductions)
            else "FULL_PL_REALIZED_RETURN_TARGET_GROWTH_DURING_QUOTE_WARMING"
        ),
        "target_reductions": target_reductions,
    }


def _select_semantic_recovery_override(
    *,
    projections: Mapping[str, Mapping[str, Any]],
    scores: Sequence[Mapping[str, Any]],
    incumbent: str,
) -> tuple[str, Mapping[str, Any]] | None:
    """Select the smallest public move that repairs the most return debt.

    Admission alone is insufficient: the ordinary service-cost minimizer can
    still choose a childward move after the PL exception has made a parentward
    candidate feasible.  This selector is intentionally based only on the
    public override certificate (component id, seconds-valued debt, and byte
    growth).  It does not inspect sessions, KV pages, or model-specific state.
    A reduction tie uses the least movement, then the stable candidate id.
    """

    candidates = []
    for score in scores:
        candidate = str(score.get("candidate_id") or "")
        if not candidate or candidate == incumbent:
            continue
        if score.get("admitted") is not True:
            continue
        override = (projections.get(candidate) or {}).get(
            "semantic_recovery_objective_override"
        )
        if not isinstance(override, Mapping) or override.get("applied") is not True:
            continue
        reductions = override.get("target_reductions") or ()
        if not isinstance(reductions, Sequence) or isinstance(reductions, (str, bytes)):
            continue
        reduction = max(
            (float(row.get("recovery_reduction_seconds", 0.0)) for row in reductions if isinstance(row, Mapping)),
            default=0.0,
        )
        movement = int(score.get("movement_bytes", 0) or 0)
        candidates.append((reduction, movement, candidate, override))
    if not candidates:
        return None
    # Prefer a strict public debt decrease.  If the candidate quote is
    # discretized and the decrease is temporarily zero, the minimum-growth
    # candidate still makes progress toward the next complete retained scope.
    best_reduction = max(row[0] for row in candidates)
    tied = [
        row
        for row in candidates
        if math.isclose(
            row[0], best_reduction, abs_tol=_RECOVERY_DEBT_TOLERANCE_SECONDS
        )
    ]
    selected = min(tied, key=lambda row: (row[1], row[2]))
    return selected[2], selected[3]


def _reoptimized_preferred(
    allocation: Mapping[str, Any],
) -> tuple[str, float, float, str, str]:
    incumbent = str(allocation.get("current_candidate_id") or "")
    rows = [
        row
        for row in allocation.get("scores") or ()
        if isinstance(row, Mapping) and row.get("admitted") is True
    ]
    by_id = {str(row.get("candidate_id") or ""): row for row in rows}
    if not incumbent or incumbent not in by_id:
        raise SemanticBackpressureAdmissionError(
            "backpressure admission must retain the incumbent"
        )
    try:
        minimum = min(float(row["expected_total_seconds"]) for row in rows)
    except (KeyError, TypeError, ValueError) as exc:
        raise SemanticBackpressureAdmissionError(
            "admitted expected cost is invalid"
        ) from exc
    if not math.isfinite(minimum) or minimum < 0.0:
        raise SemanticBackpressureAdmissionError(
            "admitted expected cost must be finite and nonnegative"
        )
    tied = [
        row
        for row in rows
        if math.isclose(
            float(row["expected_total_seconds"]),
            minimum,
            rel_tol=1e-12,
            abs_tol=_COST_TIE_ABS_SECONDS,
        )
    ]
    preferred = min(
        tied,
        key=lambda row: (
            0 if str(row["candidate_id"]) == incumbent else 1,
            int(row["movement_bytes"]),
            str(row["candidate_id"]),
        ),
    )
    current_cost = float(by_id[incumbent]["expected_total_seconds"])
    preferred_cost = float(preferred["expected_total_seconds"])
    preferred_id = str(preferred["candidate_id"])
    improvement = max(0.0, current_cost - preferred_cost)
    multiplier = _finite_nonnegative(
        "confidence multiplier", allocation.get("confidence_multiplier", 1.0)
    )
    old_preferred = str(allocation.get("preferred_candidate_id") or "")
    old_required = _finite_nonnegative(
        "required improvement", allocation.get("required_improvement_seconds", 0.0)
    )
    old_uncertainty = 0.0
    if old_preferred in by_id:
        old_uncertainty = _finite_nonnegative(
            "old comparison uncertainty",
            by_id[old_preferred].get("comparison_uncertainty_seconds", 0.0),
        )
    # Recover the candidate-independent hysteresis from the original closed
    # allocation, then apply the same confidence rule after PL filtering.
    hysteresis = max(0.0, old_required - multiplier * old_uncertainty)
    preferred_uncertainty = _finite_nonnegative(
        "preferred comparison uncertainty",
        preferred.get("comparison_uncertainty_seconds", 0.0),
    )
    required = hysteresis + multiplier * preferred_uncertainty
    authorized = (
        preferred_id
        if preferred_id != incumbent and improvement > required
        else incumbent
    )
    status = (
        "EXPECTED_COST_SWITCH_AUTHORIZED"
        if authorized != incumbent
        else "EXPECTED_COST_PREFERENCE_UNCERTAIN"
        if preferred_id != incumbent
        else "EXPECTED_COST_HOLD"
    )
    return preferred_id, improvement, required, authorized, status


def apply_semantic_backpressure_admission(
    expected_cost_shadow: Mapping[str, Any],
    *,
    frontier: Mapping[str, Any],
    quote_arm: str = "OURS_FULL",
    priority_model: str = ROUTE_EDGE_ONLY,
    may_call_effects: Sequence[ComponentMayCallEffect] = (),
    serving_info: Mapping[str, Any] | None = None,
    protected_target_floor_bytes: Mapping[str, int] | None = None,
    semantic_filter_enabled: bool = True,
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Apply route admission and the component-neutral public queue veto.

    ``semantic_filter_enabled`` is false when the caller has already lowered
    the same materialized route pressure into a bounded probe surface.  The
    public queue veto still runs in that case: it is OS safety evidence, not a
    second semantic objective.
    """

    if priority_model not in _PRIORITY_MODELS:
        raise SemanticBackpressureAdmissionError(
            "unknown semantic backpressure priority model"
        )
    if (
        priority_model == CONTINUATION_ALTERNATIVE_INTERVAL
        and not may_call_effects
    ):
        raise SemanticBackpressureAdmissionError(
            "continuation-alternative priority requires compiled MAY_CALL effects"
        )
    raw_progress = frontier.get("progress_mass")
    raw_edges = frontier.get(
        "must_return_root_mass_by_edge",
        frontier.get("exact_return_root_mass_by_edge"),
    )
    raw_realized_edges = frontier.get("realized_return_root_mass_by_edge", [])
    if not isinstance(raw_progress, Mapping) or not isinstance(raw_edges, list):
        raise SemanticBackpressureAdmissionError(
            "public frontier lacks progress or exact-return edges"
        )
    if not isinstance(raw_realized_edges, list):
        raise SemanticBackpressureAdmissionError(
            "public frontier realized-return edges are malformed"
        )
    progress = {
        str(component): _finite_nonnegative("progress root mass", mass)
        for component, mass in raw_progress.items()
    }
    edge_mass: dict[tuple[str, str], float] = {}
    for raw in raw_edges:
        if not isinstance(raw, Mapping):
            raise SemanticBackpressureAdmissionError("return edge is malformed")
        source = str(raw.get("source_component_id") or "")
        target = str(raw.get("target_component_id") or "")
        mass = _finite_nonnegative("return edge root mass", raw.get("root_mass"))
        if not source or not target or source == target or mass <= 0.0:
            raise SemanticBackpressureAdmissionError("return edge is invalid")
        edge = (source, target)
        edge_mass[edge] = edge_mass.get(edge, 0.0) + mass
    realized_edge_mass: dict[tuple[str, str], float] = {}
    for raw in raw_realized_edges:
        if not isinstance(raw, Mapping):
            raise SemanticBackpressureAdmissionError(
                "realized-return edge is malformed"
            )
        source = str(raw.get("source_component_id") or "")
        target = str(raw.get("target_component_id") or "")
        mass = _finite_nonnegative(
            "realized-return edge root mass", raw.get("root_mass")
        )
        if not source or not target or source == target or mass <= 0.0:
            raise SemanticBackpressureAdmissionError(
                "realized-return edge is invalid"
            )
        edge = (source, target)
        realized_edge_mass[edge] = realized_edge_mass.get(edge, 0.0) + mass
    route_edges = set(edge_mass) | set(realized_edge_mass)
    outgoing_must_mass = {component: 0.0 for component in progress}
    for (source, _target), mass in edge_mass.items():
        outgoing_must_mass[source] = outgoing_must_mass.get(source, 0.0) + mass
    # ``progress_mass`` and MUST_RETURN mass intentionally have different
    # scopes.  Progress is the root mass that is runnable at this cut, while
    # MUST_RETURN includes materialized continuations that may currently be
    # suspended (for example, several child continuations waiting to return
    # to one parent).  Consequently a component can have more future return
    # obligation than currently runnable progress.  Treating that perfectly
    # valid state as malformed made the online controller crash under
    # concurrent agent workloads.  Keep the excess as an audit signal and
    # retain the obligation in route-pressure calculations.
    must_return_excess = {
        component: max(
            0.0, mass - progress.get(component, 0.0)
        )
        for component, mass in outgoing_must_mass.items()
        if mass > progress.get(component, 0.0) + _SIGN_ABS_TOLERANCE
    }
    materialized_priority = {
        # This term represents current runnable service pressure.  A latent
        # return obligation is reported separately above; it must not turn
        # current component pressure into a negative quantity.
        component: max(
            0.0,
            mass - outgoing_must_mass.get(component, 0.0) / 2.0,
        )
        for component, mass in progress.items()
    }

    quote_arms = expected_cost_shadow.get("component_quotes")
    quotes = quote_arms.get(quote_arm) if isinstance(quote_arms, Mapping) else None
    if not isinstance(quotes, Mapping) or not quotes:
        raise SemanticBackpressureQuoteUnavailable(
            "Full public quote surface is absent"
        )

    candidate_rows = {}
    candidate_reserve_bytes: dict[str, int] = {}
    common_source = None
    fixed_pool_bytes = None
    pool_accounting = expected_cost_shadow.get("candidate_pool_accounting")
    components = None
    for candidate, raw_quotes in sorted(quotes.items()):
        source, target = _candidate_budget_vector(raw_quotes)
        if common_source is None:
            common_source = source
            components = set(source)
        elif source != common_source:
            raise SemanticBackpressureAdmissionError(
                "candidate quotes do not share one incumbent byte vector"
            )
        total = sum(target.values())
        accounting = (
            pool_accounting.get(str(candidate))
            if isinstance(pool_accounting, Mapping)
            else None
        )
        if isinstance(accounting, Mapping):
            pool = int(accounting.get("pool_budget_bytes") or 0)
            reserve = int(accounting.get("reserve_bytes") or 0)
            if pool <= 0 or reserve < 0 or total + reserve != pool:
                raise SemanticBackpressureAdmissionError(
                    "candidate global accounting is not byte-conserving"
                )
            candidate_pool_bytes = pool
            candidate_reserve_bytes[str(candidate)] = reserve
        else:
            # Legacy public shadows had no explicit reserve account and
            # therefore required component targets to sum to the pool.
            candidate_pool_bytes = total
            candidate_reserve_bytes[str(candidate)] = 0
        if fixed_pool_bytes is None:
            fixed_pool_bytes = candidate_pool_bytes
        elif candidate_pool_bytes != fixed_pool_bytes:
            raise SemanticBackpressureAdmissionError(
                "candidate domain does not conserve one fixed GPU-byte pool"
            )
        candidate_rows[str(candidate)] = (source, target)
    assert common_source is not None and fixed_pool_bytes is not None
    assert components is not None
    if any(
        source not in components or target not in components
        for source, target in route_edges
    ):
        raise SemanticBackpressureAdmissionError(
            "semantic edge and component quote domains differ"
        )
    if any(
        effect.source_component_id not in components
        or any(target not in components for target in effect.target_component_ids)
        for effect in may_call_effects
    ):
        raise SemanticBackpressureAdmissionError(
            "compiled MAY_CALL effects and component quote domains differ"
        )
    route_priority_intervals = (
        compile_route_priority_intervals(frontier, may_call_effects)
        if priority_model == CONTINUATION_ALTERNATIVE_INTERVAL
        else ()
    )
    interval_progress = frontier.get(
        "attained_request_mass", frontier.get("progress_mass", {})
    )
    interval_realized_edges = frontier.get(
        "realized_return_attained_request_mass_by_edge",
        frontier.get("realized_return_root_mass_by_edge", []),
    )
    interval_admission_active = bool(
        priority_model == CONTINUATION_ALTERNATIVE_INTERVAL
        and (
            (
                isinstance(interval_progress, Mapping)
                and sum(float(value) > 0.0 for value in interval_progress.values())
                >= 2
            )
            or bool(interval_realized_edges)
        )
    )

    filtered = copy.deepcopy(dict(expected_cost_shadow))
    full = filtered.get("ours_full")
    if not isinstance(full, dict):
        raise SemanticBackpressureQuoteUnavailable(
            "Full allocation surface is absent"
        )
    incumbent = str(full.get("current_candidate_id") or "")
    if incumbent not in candidate_rows:
        raise SemanticBackpressureQuoteUnavailable("Full incumbent is absent")

    # A live MUST_RETURN edge gives the target component a continuation
    # obligation even while the source component is currently runnable.  The
    # route-pressure rule below may legitimately prefer the source for the
    # first move, but it must not keep shrinking the return target after its
    # own CMM quote has become recovery-positive.  Otherwise a sequence of
    # individually small sourceward moves can silently evict the parent
    # context and destroy the very prefix locality the PL information was
    # meant to preserve.  This guard uses only public seconds-valued quotes;
    # it is not a component-specific cache policy.
    incumbent_public_quotes = (
        (expected_cost_shadow.get("component_quotes") or {}).get(quote_arm, {}).get(
            incumbent, {}
        )
    )
    if not isinstance(incumbent_public_quotes, Mapping):
        incumbent_public_quotes = {}

    projections = {}
    protected_floors = {
        str(component): int(value)
        for component, value in (protected_target_floor_bytes or {}).items()
    }
    if any(value <= 0 for value in protected_floors.values()):
        raise SemanticBackpressureAdmissionError(
            "protected target floors must be positive"
        )
    if any(component not in components for component in protected_floors):
        raise SemanticBackpressureAdmissionError(
            "protected target floor domain differs from quote components"
        )
    # OS-visible queue safety is deliberately a veto, not a component-specific
    # service model.  Compare allocation-normalized backlog rather than raw
    # request counts: after an earlier action, a smaller-budget component can
    # be more congested even with a shorter absolute queue.  This is the
    # MaxWeight pressure q_k / share_k, scaled by the fixed pool so it remains
    # in a request-like unit.  It uses only the public serving counters and
    # byte budgets; model, token, and cache-private state remain hidden.
    raw_queue_snapshot: dict[str, float] = {}
    if isinstance(serving_info, Mapping):
        for component in components:
            raw = serving_info.get(component)
            if not isinstance(raw, Mapping):
                continue
            try:
                pending = max(0.0, float(raw.get("pending_count", 0.0)))
                inflight = max(0.0, float(raw.get("in_flight_count", 0.0)))
            except (TypeError, ValueError):
                continue
            if math.isfinite(pending) and math.isfinite(inflight):
                raw_queue_snapshot[component] = pending + inflight
    queue_snapshot = {
        component: load * fixed_pool_bytes / float(common_source[component])
        for component, load in raw_queue_snapshot.items()
    }
    queue_safety_threshold = _PUBLIC_QUEUE_DIRECTION_GAP
    for candidate, (source_budget, target_budget) in candidate_rows.items():
        edge_rows = []
        alignment_root_bytes = 0.0
        affected = False
        for source, target in sorted(route_edges):
            upstream_mass = edge_mass.get((source, target), 0.0)
            realized_downstream_mass = realized_edge_mass.get(
                (source, target), 0.0
            )
            # A live source MUST_RETURN root has current + return stages left;
            # a realized target root has only its current materialized stage.
            route_pressure = upstream_mass / 2.0 - realized_downstream_mass
            budget_differential = (
                (target_budget[source] - source_budget[source])
                - (target_budget[target] - source_budget[target])
            )
            contribution = route_pressure * budget_differential
            alignment_root_bytes += contribution
            affected = affected or budget_differential != 0
            edge_rows.append(
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "must_return_upstream_root_mass": upstream_mass,
                    "realized_downstream_root_mass": realized_downstream_mass,
                    "upstream_remaining_stage_lower_bound": 2,
                    "downstream_remaining_stage_lower_bound": 1,
                    "shortest_remaining_route_pressure": route_pressure,
                    "source_minus_target_budget_delta_bytes": budget_differential,
                    "alignment_root_bytes": contribution,
                }
            )
        recovery_guard_violations = []
        protected_budget_guard_violations = []
        for target_component, floor_bytes in sorted(protected_floors.items()):
            if int(target_budget[target_component]) < floor_bytes:
                protected_budget_guard_violations.append(
                    {
                        "target_component_id": target_component,
                        "target_budget_bytes": int(target_budget[target_component]),
                        "protected_floor_bytes": floor_bytes,
                        "reason": "MUST_RETURN_TARGET_EPISODE_SHRINK_FLOOR",
                    }
                )
        candidate_public_quotes = (
            (expected_cost_shadow.get("component_quotes") or {})
            .get(quote_arm, {})
            .get(candidate, {})
        )
        if not isinstance(candidate_public_quotes, Mapping):
            candidate_public_quotes = {}
        for _source, target in sorted(route_edges):
            delta_target = target_budget[target] - source_budget[target]
            if delta_target >= 0:
                continue
            incumbent_debt = _recovery_debt_upper(
                incumbent_public_quotes.get(target, {}), target
            )
            candidate_debt = _recovery_debt_upper(
                candidate_public_quotes.get(target, {}), target
            )
            incumbent_quote = incumbent_public_quotes.get(target, {})
            candidate_quote = candidate_public_quotes.get(target, {})
            incumbent_recovery_available = bool(
                isinstance(incumbent_quote, Mapping)
                and incumbent_quote.get("available") is True
                and incumbent_quote.get("recovery_mean_seconds") is not None
            )
            candidate_recovery_available = bool(
                isinstance(candidate_quote, Mapping)
                and candidate_quote.get("available") is True
                and candidate_quote.get("recovery_mean_seconds") is not None
            )
            realized_return_mass = realized_edge_mass.get((_source, target), 0.0)
            # Once a return has actually materialized, an unavailable target
            # recovery quote is uncertainty, not evidence that the target is
            # disposable.  Hold further target shrink until its component
            # publishes a closed public quote.  This warm-up rule prevents a
            # sequence of optimistic childward moves from erasing a parent
            # continuation before the CMM has reported its residency cost.
            if (
                realized_return_mass > 0.0
                and not incumbent_recovery_available
                and not candidate_recovery_available
            ):
                recovery_guard_violations.append(
                    {
                        "source_component_id": _source,
                        "target_component_id": target,
                        "target_budget_delta_bytes": delta_target,
                        "incumbent_recovery_debt_upper_seconds": incumbent_debt,
                        "candidate_recovery_debt_upper_seconds": candidate_debt,
                        "reason": "MUST_RETURN_TARGET_RECOVERY_QUOTE_UNAVAILABLE",
                        "realized_return_mass": realized_return_mass,
                    }
                )
                continue
            # The target is an upstream continuation destination.  Once its
            # public recovery debt is non-zero, a further target shrink is a
            # semantic regression even if the source queue still looks busy.
            if (
                candidate_debt > _RECOVERY_DEBT_TOLERANCE_SECONDS
                and candidate_debt >= incumbent_debt
            ):
                # A return target may still need to yield a bounded amount of
                # capacity when its source owns a materially larger public
                # backlog.  The episode floor above is the hard semantic
                # protection; the queue sign is the OS evidence that the
                # donor is currently service-bound.  Without this exception
                # the recovery quote becomes a one-way veto, so Full can
                # never react to a sustained child backlog even while the
                # parent queue is empty.
                donor_load = float(queue_snapshot.get(_source, 0.0) or 0.0)
                receiver_load = float(queue_snapshot.get(target, 0.0) or 0.0)
                queue_contradiction = (
                    donor_load >= _PUBLIC_QUEUE_DIRECTION_GAP
                    and receiver_load + _PUBLIC_QUEUE_DIRECTION_GAP
                    <= donor_load
                )
                if queue_contradiction and int(target_budget[target]) >= int(
                    protected_floors.get(target, 0)
                ):
                    continue
                recovery_guard_violations.append(
                    {
                        "source_component_id": _source,
                        "target_component_id": target,
                        "target_budget_delta_bytes": delta_target,
                        "incumbent_recovery_debt_upper_seconds": incumbent_debt,
                        "candidate_recovery_debt_upper_seconds": candidate_debt,
                        "public_queue_donor_load": donor_load,
                        "public_queue_receiver_load": receiver_load,
                    }
                )
        component_terms = []
        materialized_alignment_root_bytes = 0.0
        materialized_affected = False
        for component in sorted(components):
            delta = target_budget[component] - source_budget[component]
            contribution = materialized_priority.get(component, 0.0) * delta
            materialized_alignment_root_bytes += contribution
            materialized_affected = materialized_affected or delta != 0
            component_terms.append(
                {
                    "component_id": component,
                    "live_progress_root_mass": progress.get(component, 0.0),
                    "outgoing_must_return_root_mass": outgoing_must_mass.get(
                        component, 0.0
                    ),
                    "materialized_remaining_route_priority": (
                        materialized_priority.get(component, 0.0)
                    ),
                    "target_minus_source_budget_delta_bytes": delta,
                    "alignment_root_bytes": contribution,
                }
            )
        interval_alignment = None
        if priority_model == CONTINUATION_ALTERNATIVE_INTERVAL:
            interval_alignment = align_candidate_bytes(
                route_priority_intervals,
                source_budget_bytes=source_budget,
                target_budget_bytes=target_budget,
                source_reserve_bytes=candidate_reserve_bytes[incumbent],
                target_reserve_bytes=candidate_reserve_bytes[candidate],
            )
            selected_alignment = None
            selected_affected = interval_alignment.movement_bytes > 0
            semantic_evidence_present = interval_admission_active
        elif priority_model == MATERIALIZED_REMAINING_ROUTE:
            selected_alignment = materialized_alignment_root_bytes
            selected_affected = materialized_affected
            semantic_evidence_present = bool(progress)
        else:
            selected_alignment = alignment_root_bytes
            selected_affected = affected
            semantic_evidence_present = bool(route_edges)
        normalized_alignment = (
            None
            if selected_alignment is None
            else selected_alignment / float(fixed_pool_bytes)
        )
        if not semantic_filter_enabled:
            admitted = True
        elif interval_alignment is not None:
            admitted = bool(
                candidate == incumbent
                or not semantic_evidence_present
                or not selected_affected
                or interval_alignment.classification != ROBUST_OPPOSITION
            )
        else:
            admitted = bool(
                candidate == incumbent
                or not semantic_evidence_present
                or not selected_affected
                or (
                    normalized_alignment is not None
                    and normalized_alignment > _SIGN_ABS_TOLERANCE
                )
            )
        if candidate != incumbent and recovery_guard_violations:
            admitted = False
        if candidate != incumbent and protected_budget_guard_violations:
            admitted = False
        semantic_recovery_override = _semantic_recovery_objective_override(
            quote_arm=quote_arm,
            candidate=candidate,
            incumbent=incumbent,
            source_budget=source_budget,
            target_budget=target_budget,
            candidate_quotes=candidate_public_quotes,
            incumbent_quotes=incumbent_public_quotes,
            route_edges=tuple(route_edges),
            realized_edge_mass=realized_edge_mass,
            queue_snapshot=queue_snapshot,
        )
        semantic_direction_robustly_opposes_recovery = bool(
            candidate != incumbent
            and selected_affected
            and (
                (
                    interval_alignment is not None
                    and interval_alignment.classification == ROBUST_OPPOSITION
                )
                or (
                    interval_alignment is None
                    and selected_alignment is not None
                    and selected_alignment <= _SIGN_ABS_TOLERANCE
                )
            )
        )
        if semantic_direction_robustly_opposes_recovery:
            # Recovery is a component-neutral secondary cost on a direction
            # authorized by the current program cut.  It is not permission to
            # move bytes against that cut.  In particular, a few realized
            # returns cannot drain a component that still owns most of the
            # materialized MUST_RETURN frontier.
            semantic_recovery_override = None
        if candidate != incumbent and semantic_recovery_override is not None:
            # A Full-only PL exception may override the public queue veto only
            # after the current semantic direction has admitted the move.  It
            # never overrides a target-shrink recovery guard.
            if not recovery_guard_violations:
                admitted = True
        os_queue_safety_admitted = True
        os_queue_safety_reason = "NO_PUBLIC_QUEUE_CONTRADICTION"
        if candidate != incumbent and len(queue_snapshot) == len(components):
            positive = [
                component
                for component, delta in (
                    (name, target_budget[name] - source_budget[name])
                    for name in components
                )
                if delta > 0
            ]
            negative = [
                component
                for component, delta in (
                    (name, target_budget[name] - source_budget[name])
                    for name in components
                )
                if delta < 0
            ]
            receiver_load = max((queue_snapshot[name] for name in positive), default=0.0)
            donor_load = max((queue_snapshot[name] for name in negative), default=0.0)
            if (
                positive
                and negative
                and donor_load >= queue_safety_threshold
                and receiver_load + queue_safety_threshold <= donor_load
            ):
                os_queue_safety_admitted = False
                os_queue_safety_reason = (
                    "PUBLIC_QUEUE_DIRECTION_CONTRADICTION"
                )
                # A recovery quote is a secondary cost, not permission to
                # drain a component that is observably more backlogged.  The
                # previous implementation let the recovery exception cross
                # this gate when its debt exceeded 0.5 s; in the multi-LLM
                # trace that repeatedly moved capacity away from the child
                # while its queue was already growing.  Keep the queue veto
                # hard and let a fresh cut re-authorize the reverse direction
                # once the public service imbalance changes.
                admitted = False
        projections[candidate] = {
            "candidate_id": candidate,
            "target_budget_bytes": dict(sorted(target_budget.items())),
            "fixed_pool_bytes": fixed_pool_bytes,
            "route_affected": selected_affected,
            "normalized_backpressure_alignment": normalized_alignment,
            "continuation_priority_alignment": (
                None
                if interval_alignment is None
                else {
                    **interval_alignment.to_mapping(),
                    "lower_normalized_alignment": (
                        interval_alignment.lower_root_bytes
                        / float(fixed_pool_bytes)
                    ),
                    "upper_normalized_alignment": (
                        interval_alignment.upper_root_bytes
                        / float(fixed_pool_bytes)
                    ),
                }
            ),
            "admitted": admitted,
            "os_queue_safety_admitted": os_queue_safety_admitted,
            "os_queue_safety_reason": os_queue_safety_reason,
            "semantic_recovery_objective_override": (
                semantic_recovery_override
                if semantic_recovery_override is not None
                and not recovery_guard_violations
                else None
            ),
            "semantic_recovery_target_guard_admitted": not bool(
                recovery_guard_violations
            ),
            "semantic_recovery_target_guard_violations": recovery_guard_violations,
            "semantic_protected_budget_guard_admitted": not bool(
                protected_budget_guard_violations
            ),
            "semantic_protected_budget_guard_violations": (
                protected_budget_guard_violations
            ),
            "public_queue_load": dict(sorted(queue_snapshot.items())),
            "raw_public_queue_load": dict(sorted(raw_queue_snapshot.items())),
            "edge_terms": edge_rows,
            "component_stage_terms": component_terms,
        }

    score_ids = set()
    for score in full.get("scores") or ():
        if not isinstance(score, dict):
            raise SemanticBackpressureAdmissionError("Full score is malformed")
        candidate = str(score.get("candidate_id") or "")
        if candidate not in projections:
            raise SemanticBackpressureAdmissionError(
                "Full score and quote candidate domains differ"
            )
        score_ids.add(candidate)
        originally_admitted = score.get("admitted") is True
        route_admitted = bool(projections[candidate]["admitted"])
        score["admitted_before_semantic_backpressure"] = originally_admitted
        score["semantic_backpressure_admitted"] = route_admitted
        score["continuation_priority_classification"] = (
            (
                projections[candidate].get(
                    "continuation_priority_alignment"
                )
                or {}
            ).get("classification")
        )
        score["admitted"] = originally_admitted and route_admitted
    if not semantic_filter_enabled:
        # During a bounded probe the expected-cost allocator may intentionally
        # omit candidates whose component-local preview is unavailable.  The
        # OS queue veto must inspect that same actionable score subdomain; it
        # must never make an unavailable private target visible to GMM.
        projections = {
            candidate: projection
            for candidate, projection in projections.items()
            if candidate in score_ids
        }
    if score_ids != set(projections):
        raise SemanticBackpressureAdmissionError(
            "Full score and quote candidate domains differ"
        )

    original_preferred = str(full.get("preferred_candidate_id") or "")
    preferred, improvement, required, authorized, status = (
        _reoptimized_preferred(full)
    )
    ambiguous_preferred_forced_to_probe = bool(
        priority_model == CONTINUATION_ALTERNATIVE_INTERVAL
        and interval_admission_active
        and preferred != incumbent
        and (
            projections[preferred].get("continuation_priority_alignment") or {}
        ).get("classification")
        == AMBIGUOUS_MINIMUM_BYTE_PROBE
    )
    if ambiguous_preferred_forced_to_probe:
        # The mean-cost direction is useful, but the unresolved continuation
        # does not justify a multi-edge jump.  Receding control will therefore
        # choose its nearest jointly improving byte candidate and remeasure.
        authorized = incumbent
        status = "EXPECTED_COST_PREFERENCE_UNCERTAIN"
    semantic_recovery_override_selection = _select_semantic_recovery_override(
        projections=projections,
        scores=full.get("scores") or (),
        incumbent=incumbent,
    )
    if semantic_recovery_override_selection is not None:
        override_candidate, _override_certificate = (
            semantic_recovery_override_selection
        )
        # This is a bounded PL objective applied only after ordinary
        # feasibility, route, and public-queue admission checks.  It is not a
        # preload hint and does not expose any component-private state.
        preferred = override_candidate
        authorized = override_candidate
        status = "FULL_PL_RECOVERY_TARGET_GROWTH"
        semantic_probe_authorization = None
    semantic_probe_authorization = None
    if (
        priority_model == CONTINUATION_ALTERNATIVE_INTERVAL
        and interval_admission_active
        and preferred != incumbent
        and authorized == incumbent
        and (
            projections.get(preferred, {})
            .get("continuation_priority_alignment")
            or {}
        ).get("classification")
        == ROBUST_DESCENT
    ):
        # A robust PL interval is stronger than an uncertain point estimate,
        # but it still authorizes only one bounded geometric probe.  Pick the
        # largest robust candidate within the generic 35% donor trust region;
        # this avoids both speculative preloading and a long sequence of tiny
        # resize operations.  The bound is expressed only in public bytes and
        # applies identically to every component type.
        robust_candidates = []
        for candidate, projection in projections.items():
            if candidate == incumbent or not projection.get("admitted"):
                continue
            alignment = projection.get("continuation_priority_alignment") or {}
            if alignment.get("classification") != ROBUST_DESCENT:
                continue
            source, target = candidate_rows[candidate]
            donor = [
                int(source[component])
                for component in source
                if int(target[component]) < int(source[component])
            ]
            if not donor:
                continue
            movement = sum(
                abs(int(target[component]) - int(source[component]))
                for component in source
            ) + abs(
                candidate_reserve_bytes[candidate]
                - candidate_reserve_bytes[incumbent]
            )
            robust_candidates.append(
                (movement, min(donor), str(candidate))
            )
        if robust_candidates:
            cap = max(1, int(min(item[1] for item in robust_candidates) * 0.35))
            within = [item for item in robust_candidates if item[0] <= cap]
            selected = max(within or robust_candidates, key=lambda item: (item[0], item[2]))
            authorized = selected[2]
            status = "SEMANTIC_ROBUST_BOUNDED_PROBE"
            semantic_probe_authorization = {
                "candidate_id": authorized,
                "movement_bytes": selected[0],
                "donor_trust_region_bytes": cap,
                "classification": ROBUST_DESCENT,
                "future_trace_suffix_used": False,
                "branch_probability_used": False,
                "component_native_state_used": False,
                "component_type_used": False,
            }
    full["preferred_candidate_id_before_semantic_backpressure"] = original_preferred
    full["preferred_candidate_id"] = preferred
    full["expected_improvement_seconds"] = improvement
    full["required_improvement_seconds"] = required
    full["authorized_candidate_id"] = authorized
    full["status"] = status
    full["semantic_backpressure_admission_reoptimized"] = True
    report = {
        "schema_version": "ame.semantic-backpressure-admission.v4",
        "policy": "REMAINING_ROUTE_FILTER_THEN_REOPTIMIZE",
        "priority_model": priority_model,
        "semantic_route_filter_enabled": semantic_filter_enabled,
        "protected_target_floor_bytes": dict(sorted(protected_floors.items())),
        "theory": (
            "SHORTEST_REMAINING_MANDATORY_ROUTE_PRIORITY_PLUS_"
            "BACKPRESSURE_SIGN_DESCENT"
        ),
        "comparison_unit": "ROOT_TIMES_GPU_MEMORY_BYTES",
        "strict_zero_tie_holds_incumbent": True,
        "os_queue_safety_gate": {
            "enabled": bool(queue_snapshot),
            "policy": "VETO_PUBLIC_QUEUE_DIRECTION_CONTRADICTION",
            "threshold": queue_safety_threshold,
            "queue_load_unit": (
                "PENDING_PLUS_IN_FLIGHT_TIMES_FIXED_POOL_OVER_CURRENT_BUDGET"
            ),
            "component_native_state_used": False,
            "public_queue_load": dict(sorted(queue_snapshot.items())),
            "raw_public_queue_load": dict(sorted(raw_queue_snapshot.items())),
        },
        "must_return_edge_count": len(edge_mass),
        "must_return_exceeds_live_progress": bool(must_return_excess),
        "must_return_excess_root_mass_by_component": dict(
            sorted(must_return_excess.items())
        ),
        "realized_return_edge_count": len(realized_edge_mass),
        "route_edge_count": len(route_edges),
        "remaining_stage_lower_bounds": {"must_return_source": 2, "realized_target": 1},
        "candidate_projections": [
            projections[candidate] for candidate in sorted(projections)
        ],
        "preferred_candidate_id_before_admission": original_preferred,
        "preferred_candidate_id_after_admission": preferred,
        "expected_improvement_seconds_after_admission": improvement,
        "required_improvement_seconds_after_admission": required,
        "authorized_candidate_id_after_admission": authorized,
        "ambiguous_preferred_forced_to_byte_probe": (
            ambiguous_preferred_forced_to_probe
        ),
        "semantic_robust_bounded_probe": semantic_probe_authorization,
        "semantic_recovery_override_selection": (
            None
            if semantic_recovery_override_selection is None
            else {
                "candidate_id": semantic_recovery_override_selection[0],
                "certificate": dict(semantic_recovery_override_selection[1]),
                "selection_rule": (
                    "MAX_PUBLIC_RECOVERY_DEBT_REDUCTION_THEN_MIN_MOVEMENT"
                ),
                "component_native_state_used": False,
                "component_type_used": False,
                "page_count_used": False,
            }
        ),
        "continuation_interval_admission_active": interval_admission_active,
        "continuation_interval_activation": (
            "MATERIALIZED_MULTI_COMPONENT_COMPETITION_OR_REALIZED_RETURN"
        ),
        "unmaterialized_target_preloaded": False,
        "future_trace_suffix_used": False,
        "branch_probability_used": False,
        "component_native_state_used": False,
        "component_type_used": False,
        "page_count_used": False,
        "attained_continuation_depth_used": bool(
            priority_model == CONTINUATION_ALTERNATIVE_INTERVAL
            and frontier.get("attained_request_mass")
        ),
        "attained_continuation_depth_is_future_prediction": False,
        "priority_mass_unit": (
            "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
            if route_priority_intervals
            and route_priority_intervals[0].priority_mass_unit
            == "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
            else "ROOT"
        ),
        "component_aggregate_progress_used_for_route_priority": (
            priority_model
            in {
                MATERIALIZED_REMAINING_ROUTE,
                CONTINUATION_ALTERNATIVE_INTERVAL,
            }
        ),
        "materialized_component_priority": dict(
            sorted(materialized_priority.items())
        ),
        "continuation_component_priority_intervals": [
            item.to_mapping() for item in route_priority_intervals
        ],
        "continuation_alignment_class_counts": {
            classification: sum(
                1
                for projection in projections.values()
                if (
                    projection.get("continuation_priority_alignment") or {}
                ).get("classification")
                == classification
            )
            for classification in (
                ROBUST_DESCENT,
                AMBIGUOUS_MINIMUM_BYTE_PROBE,
                ROBUST_OPPOSITION,
            )
        },
    }
    filtered["semantic_backpressure_admission"] = report
    return filtered, report
