"""Component-agnostic receding policy over public expected-cost quotes."""

from __future__ import annotations

import math
from dataclasses import dataclass, replace
from typing import Any, Mapping

from gmm.online.contracts import ROBUST_DESCENT


class ExpectedCostRecedingPolicyError(ValueError):
    pass


_COST_TIE_ABS_SECONDS = 1e-9


def _finite(name: str, value: Any, *, nonnegative: bool = False) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise ExpectedCostRecedingPolicyError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or (nonnegative and result < 0.0):
        raise ExpectedCostRecedingPolicyError(
            f"{name} must be finite" + (" and nonnegative" if nonnegative else "")
        )
    return result


def _direction(
    quotes: Mapping[str, Mapping[str, Any]],
) -> tuple[tuple[str, int], ...]:
    result = []
    for component, quote in sorted(quotes.items()):
        source = int(quote["source_budget_bytes"])
        target = int(quote["target_budget_bytes"])
        result.append((str(component), (target > source) - (target < source)))
    return tuple(result)


def _unique_robust_semantic_direction(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> tuple[tuple[str, int], ...] | None:
    """Return one PL-robust byte direction independent of candidate identity.

    Exact byte candidates may disappear for a cut while a CMM has locked
    state.  The continuation partial order is coarser and remains meaningful:
    all robust candidates on one side of the incumbent share the same sign
    vector.  Multiple robust sign vectors fail closed instead of inventing a
    scalar tie-break.
    """

    allocation = _allocation(expected_cost_shadow, arm=arm)
    quotes = (expected_cost_shadow.get("component_quotes") or {}).get(arm)
    if not isinstance(quotes, Mapping):
        return None
    incumbent = str(allocation.get("current_candidate_id") or "")
    directions = {
        _direction(quotes[candidate])
        for score in allocation.get("scores") or ()
        if isinstance(score, Mapping)
        and score.get("admitted") is True
        and str(score.get("candidate_id") or "") != incumbent
        and score.get("continuation_priority_classification") == ROBUST_DESCENT
        for candidate in (str(score.get("candidate_id") or ""),)
        if candidate in quotes
    }
    return next(iter(directions)) if len(directions) == 1 else None


@dataclass(frozen=True)
class BoundedExpectedCostPreference:
    incumbent_candidate_id: str
    global_preferred_candidate_id: str
    bounded_candidate_id: str
    expected_improvement_seconds: float
    movement_bytes: int
    direction: tuple[tuple[str, int], ...]
    semantic_veto: bool = False
    confidence_status: str = "NOT_APPLICABLE"
    service_feasibility_recovery: bool = False


DIRECT_FEASIBLE_GLOBAL_TARGET = "DIRECT_FEASIBLE_GLOBAL_TARGET"
MINIMUM_BYTE_DESCENT_STEP = "MINIMUM_BYTE_DESCENT_STEP"
CONFIDENCE_BOUNDED_BYTE_PROBE = "CONFIDENCE_BOUNDED_BYTE_PROBE"
FULL_GLOBAL_MINIMIZER = "FULL_GLOBAL_MINIMIZER"
OS_SANCTIONED_SEMANTIC_GUARD = "OS_SANCTIONED_SEMANTIC_GUARD"
OS_SANCTIONED_SEMANTIC_PARETO_DESCENT = (
    "OS_SANCTIONED_SEMANTIC_PARETO_DESCENT"
)
OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT = (
    "OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT"
)
OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT = (
    "OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT"
)


def _allocation(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> Mapping[str, Any]:
    arm_key = {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}.get(arm)
    if arm_key is None:
        raise ExpectedCostRecedingPolicyError("unknown policy arm")
    allocation = expected_cost_shadow.get(arm_key)
    if not isinstance(allocation, Mapping):
        raise ExpectedCostRecedingPolicyError(
            "expected-cost allocation is unavailable"
        )
    return allocation


def _incumbent_budget_vector(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> tuple[tuple[str, int], ...]:
    """Return the incumbent's public byte identity, independent of its label.

    Adaptive lattices use local directional names (for example ``q2``), while
    an exact CMM projection is named by a stable budget digest.  The same
    committed vector can therefore receive a different candidate id on the
    next recompiled cut.  Candidate labels are provenance; pool-conserving
    public bytes are the actual control state.
    """

    allocation = _allocation(expected_cost_shadow, arm=arm)
    incumbent = str(allocation.get("current_candidate_id") or "")
    quotes = (expected_cost_shadow.get("component_quotes") or {}).get(arm)
    current = quotes.get(incumbent) if isinstance(quotes, Mapping) else None
    if not incumbent or not isinstance(current, Mapping) or not current:
        raise ExpectedCostRecedingPolicyError(
            "incumbent public budget vector is unavailable"
        )
    result = []
    for component, quote in sorted(current.items()):
        if not isinstance(quote, Mapping):
            raise ExpectedCostRecedingPolicyError(
                "incumbent component quote is malformed"
            )
        source = int(quote.get("source_budget_bytes") or 0)
        target = int(quote.get("target_budget_bytes") or 0)
        if source < 0 or target != source:
            raise ExpectedCostRecedingPolicyError(
                "incumbent component quote is not a nonnegative byte no-op"
            )
        result.append((str(component), target))
    return tuple(result)


def confidence_bounded_preference(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> BoundedExpectedCostPreference:
    """Use a global target only after its paired uncertainty gate clears.

    An uncertain mean preference is still useful as an exploration direction,
    but it does not justify the regret of a multi-edge jump.  The controller
    therefore executes at most the nearest improving byte-lattice edge and
    re-estimates from the resulting incumbent.  This is a component-neutral
    trust region: it consumes only public seconds, uncertainty authorization,
    and byte targets, never a native page or cache statistic.
    """

    allocation = _allocation(expected_cost_shadow, arm=arm)
    incumbent = str(allocation.get("current_candidate_id") or "")
    preferred = str(allocation.get("preferred_candidate_id") or "")
    authorized = str(allocation.get("authorized_candidate_id") or "")
    if not incumbent or not preferred or not authorized:
        raise ExpectedCostRecedingPolicyError(
            "confidence-bounded projection requires allocator authorization"
        )
    admitted_ids = {
        str(item.get("candidate_id") or "")
        for item in allocation.get("scores") or ()
        if isinstance(item, Mapping) and item.get("admitted") is True
    }
    if incumbent not in admitted_ids:
        raise ExpectedCostRecedingPolicyError(
            "confidence-bounded incumbent is not admitted"
        )
    if preferred not in admitted_ids:
        # Admission is the final safety authority.  It dominates an optimizer
        # authorization computed by an earlier layer, including a stale
        # authorization of the now-filtered target.  The only safe action is
        # to keep the admitted incumbent and wait for the next closed cut.
        quotes = (expected_cost_shadow.get("component_quotes") or {}).get(arm)
        if not isinstance(quotes, Mapping) or incumbent not in quotes:
            raise ExpectedCostRecedingPolicyError(
                "confidence-bounded incumbent quote is unavailable"
            )
        return BoundedExpectedCostPreference(
            incumbent_candidate_id=incumbent,
            global_preferred_candidate_id=preferred,
            bounded_candidate_id=incumbent,
            expected_improvement_seconds=0.0,
            movement_bytes=0,
            direction=_direction(quotes[incumbent]),
            confidence_status="ADMISSION_BOUNDED_HOLD",
        )
    if preferred == incumbent:
        return replace(
            direct_preference(expected_cost_shadow, arm=arm),
            confidence_status="CONFIDENCE_HOLD",
        )
    if authorized == preferred:
        return replace(
            direct_preference(expected_cost_shadow, arm=arm),
            confidence_status="CONFIDENT_GLOBAL_TARGET",
        )
    if authorized != incumbent:
        raise ExpectedCostRecedingPolicyError(
            "allocator authorization is neither incumbent nor preference"
        )
    return replace(
        adjacent_preference(expected_cost_shadow, arm=arm),
        confidence_status="UNCERTAIN_MINIMUM_BYTE_PROBE",
    )


def _base_preference(
    expected_cost_shadow: Mapping[str, Any],
    *,
    arm: str,
    action_projection: str,
) -> BoundedExpectedCostPreference:
    allocation = _allocation(expected_cost_shadow, arm=arm)
    if allocation.get("status") == "SERVICE_FEASIBILITY_RECOVERY_REQUIRED":
        incumbent = str(allocation.get("current_candidate_id") or "")
        target = str(allocation.get("authorized_candidate_id") or "")
        quotes = (expected_cost_shadow.get("component_quotes") or {}).get(arm)
        scores = {
            str(item.get("candidate_id") or ""): item
            for item in allocation.get("scores") or ()
            if isinstance(item, Mapping)
        }
        if (
            not incumbent
            or not target
            or target == incumbent
            or not isinstance(quotes, Mapping)
            or target not in quotes
            or target not in scores
            or (
                scores[target].get("admitted") is not True
                and not (
                    allocation.get("serialized_service_recovery") is True
                    and scores[target].get("recovery_admitted") is True
                )
            )
        ):
            raise ExpectedCostRecedingPolicyError(
                "service-feasibility recovery target is unavailable"
            )
        return BoundedExpectedCostPreference(
            incumbent_candidate_id=incumbent,
            global_preferred_candidate_id=target,
            bounded_candidate_id=target,
            expected_improvement_seconds=0.0,
            movement_bytes=int(scores[target]["movement_bytes"]),
            direction=_direction(quotes[target]),
            confidence_status="SERVICE_FEASIBILITY_RECOVERY_REQUIRED",
            service_feasibility_recovery=True,
        )
    if action_projection == DIRECT_FEASIBLE_GLOBAL_TARGET:
        return replace(
            direct_preference(expected_cost_shadow, arm=arm),
            confidence_status="MEAN_GLOBAL_TARGET",
        )
    if action_projection == MINIMUM_BYTE_DESCENT_STEP:
        return replace(
            adjacent_preference(expected_cost_shadow, arm=arm),
            confidence_status="UNCONDITIONAL_MINIMUM_BYTE_STEP",
        )
    if action_projection == CONFIDENCE_BOUNDED_BYTE_PROBE:
        return confidence_bounded_preference(expected_cost_shadow, arm=arm)
    raise ExpectedCostRecedingPolicyError("unknown action projection")


def adjacent_preference(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> BoundedExpectedCostPreference:
    """Project the global mean optimum onto its nearest improving byte move."""

    arm_key = {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}.get(arm)
    if arm_key is None:
        raise ExpectedCostRecedingPolicyError("unknown policy arm")
    allocation = expected_cost_shadow.get(arm_key)
    quote_arms = expected_cost_shadow.get("component_quotes") or {}
    quotes = quote_arms.get(arm)
    if not isinstance(allocation, Mapping) or not isinstance(quotes, Mapping):
        raise ExpectedCostRecedingPolicyError("expected-cost shadow is unavailable")
    incumbent = str(allocation.get("current_candidate_id") or "")
    global_preferred = str(allocation.get("preferred_candidate_id") or "")
    scores = {
        str(item.get("candidate_id") or ""): item
        for item in allocation.get("scores") or ()
        if isinstance(item, Mapping) and item.get("admitted") is True
    }
    if incumbent not in scores or global_preferred not in scores:
        raise ExpectedCostRecedingPolicyError(
            "incumbent or preferred candidate is not admitted"
        )
    if incumbent not in quotes or global_preferred not in quotes:
        raise ExpectedCostRecedingPolicyError("candidate quote domain is incomplete")
    current_cost = _finite(
        "incumbent expected cost",
        scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )
    if global_preferred == incumbent:
        return BoundedExpectedCostPreference(
            incumbent_candidate_id=incumbent,
            global_preferred_candidate_id=global_preferred,
            bounded_candidate_id=incumbent,
            expected_improvement_seconds=0.0,
            movement_bytes=0,
            direction=_direction(quotes[incumbent]),
        )
    target_direction = _direction(quotes[global_preferred])
    improving = []
    for candidate, score in scores.items():
        if candidate == incumbent or candidate not in quotes:
            continue
        cost = _finite(
            "candidate expected cost",
            score["expected_total_seconds"],
            nonnegative=True,
        )
        movement = int(score["movement_bytes"])
        if movement <= 0:
            raise ExpectedCostRecedingPolicyError(
                "non-incumbent movement must be positive"
            )
        if (
            cost < current_cost
            and not math.isclose(
                cost,
                current_cost,
                rel_tol=1e-12,
                abs_tol=_COST_TIE_ABS_SECONDS,
            )
            and _direction(quotes[candidate]) == target_direction
        ):
            improving.append((movement, cost, candidate))
    if not improving:
        raise ExpectedCostRecedingPolicyError(
            "global preference has no improving same-direction candidate"
        )
    movement, cost, bounded = min(improving)
    return BoundedExpectedCostPreference(
        incumbent_candidate_id=incumbent,
        global_preferred_candidate_id=global_preferred,
        bounded_candidate_id=bounded,
        expected_improvement_seconds=current_cost - cost,
        movement_bytes=movement,
        direction=target_direction,
    )


def direct_preference(
    expected_cost_shadow: Mapping[str, Any], *, arm: str
) -> BoundedExpectedCostPreference:
    """Return the exact feasible global minimizer for the current closed cut.

    Candidate admission, recovery debt, and direct transition cost have already
    been closed by the component quotes.  Splitting that solution into smaller
    byte moves is therefore not a trust-region approximation of the stated
    objective: it pays additional setup costs and invalidates the cut between
    steps.  Receding-horizon control instead executes this target once and
    re-optimizes from the newly confirmed incumbent at the next cut.
    """

    arm_key = {"OURS_OS": "ours_os", "OURS_FULL": "ours_full"}.get(arm)
    if arm_key is None:
        raise ExpectedCostRecedingPolicyError("unknown policy arm")
    allocation = expected_cost_shadow.get(arm_key)
    quote_arms = expected_cost_shadow.get("component_quotes") or {}
    quotes = quote_arms.get(arm)
    if not isinstance(allocation, Mapping) or not isinstance(quotes, Mapping):
        raise ExpectedCostRecedingPolicyError("expected-cost shadow is unavailable")
    incumbent = str(allocation.get("current_candidate_id") or "")
    preferred = str(allocation.get("preferred_candidate_id") or "")
    scores = {
        str(item.get("candidate_id") or ""): item
        for item in allocation.get("scores") or ()
        if isinstance(item, Mapping) and item.get("admitted") is True
    }
    if incumbent not in scores or preferred not in scores:
        raise ExpectedCostRecedingPolicyError(
            "incumbent or preferred candidate is not admitted"
        )
    if incumbent not in quotes or preferred not in quotes:
        raise ExpectedCostRecedingPolicyError("candidate quote domain is incomplete")
    current_cost = _finite(
        "incumbent expected cost",
        scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )
    preferred_cost = _finite(
        "preferred expected cost",
        scores[preferred]["expected_total_seconds"],
        nonnegative=True,
    )
    improvement = current_cost - preferred_cost
    if preferred == incumbent:
        improvement = 0.0
    elif improvement <= 0.0 or math.isclose(
        improvement,
        0.0,
        rel_tol=1e-12,
        abs_tol=_COST_TIE_ABS_SECONDS,
    ):
        raise ExpectedCostRecedingPolicyError(
            "preferred candidate does not strictly improve the incumbent"
        )
    movement = int(scores[preferred]["movement_bytes"])
    if preferred != incumbent and movement <= 0:
        raise ExpectedCostRecedingPolicyError(
            "non-incumbent movement must be positive"
        )
    return BoundedExpectedCostPreference(
        incumbent_candidate_id=incumbent,
        global_preferred_candidate_id=preferred,
        bounded_candidate_id=preferred,
        expected_improvement_seconds=improvement,
        movement_bytes=movement,
        direction=_direction(quotes[preferred]),
    )


def os_sanctioned_semantic_guard_preference(
    expected_cost_shadow: Mapping[str, Any],
    *,
    action_projection: str,
) -> BoundedExpectedCostPreference:
    """Allow an OS action only when it also improves the semantic objective.

    Agent semantics act as a stability guard over the component-opaque OS
    controller.  They may veto a physically attractive transition that raises
    worst-case continuation regret, but may not initiate a transition that the
    current OS objective does not support.  This Pareto rule has no fitted
    weight between the two objectives.
    """

    os_preference = _base_preference(
        expected_cost_shadow,
        arm="OURS_OS",
        action_projection=action_projection,
    )
    incumbent = os_preference.incumbent_candidate_id
    target = os_preference.bounded_candidate_id
    if target == incumbent:
        return os_preference

    allocation = expected_cost_shadow.get("ours_full")
    quote_arms = expected_cost_shadow.get("component_quotes") or {}
    quotes = quote_arms.get("OURS_FULL")
    if not isinstance(allocation, Mapping) or not isinstance(quotes, Mapping):
        raise ExpectedCostRecedingPolicyError("Full semantic shadow is unavailable")
    if str(allocation.get("current_candidate_id") or "") != incumbent:
        raise ExpectedCostRecedingPolicyError(
            "OS and Full shadows disagree on the incumbent"
        )
    scores = {
        str(item.get("candidate_id") or ""): item
        for item in allocation.get("scores") or ()
        if isinstance(item, Mapping) and item.get("admitted") is True
    }
    if incumbent not in scores or target not in scores:
        raise ExpectedCostRecedingPolicyError(
            "semantic guard candidate is not admitted"
        )
    if incumbent not in quotes or target not in quotes:
        raise ExpectedCostRecedingPolicyError(
            "Full semantic quote domain is incomplete"
        )
    current_cost = _finite(
        "Full incumbent expected cost",
        scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )
    target_cost = _finite(
        "Full OS-target expected cost",
        scores[target]["expected_total_seconds"],
        nonnegative=True,
    )
    semantic_improvement = current_cost - target_cost
    jointly_improving = semantic_improvement > 0.0 and not math.isclose(
        semantic_improvement,
        0.0,
        rel_tol=1e-12,
        abs_tol=_COST_TIE_ABS_SECONDS,
    )
    if not jointly_improving:
        return BoundedExpectedCostPreference(
            incumbent_candidate_id=incumbent,
            global_preferred_candidate_id=(
                os_preference.global_preferred_candidate_id
            ),
            bounded_candidate_id=incumbent,
            expected_improvement_seconds=0.0,
            movement_bytes=0,
            direction=_direction(quotes[incumbent]),
            semantic_veto=True,
            confidence_status=os_preference.confidence_status,
        )
    return BoundedExpectedCostPreference(
        incumbent_candidate_id=incumbent,
        global_preferred_candidate_id=os_preference.global_preferred_candidate_id,
        bounded_candidate_id=target,
        expected_improvement_seconds=min(
            os_preference.expected_improvement_seconds,
            semantic_improvement,
        ),
        movement_bytes=os_preference.movement_bytes,
        direction=_direction(quotes[target]),
        confidence_status=os_preference.confidence_status,
    )


def os_sanctioned_semantic_pareto_preference(
    expected_cost_shadow: Mapping[str, Any],
    *,
    action_projection: str,
) -> BoundedExpectedCostPreference:
    """Choose a semantic target only from the joint OS/Full descent set.

    The guard above can either accept the OS minimizer or hold.  That misses a
    useful third case: another candidate can improve both the component-opaque
    OS objective and the continuation-aware Full objective.  This rule uses no
    fitted exchange rate between them.  OS defines the joint descent set.  A
    PL-robust interval descent is then a lexicographic refinement of that set,
    even when a noisy OS global minimizer points in the opposite direction.
    Ambiguous candidates remain restricted to the OS minimizer direction.
    """

    os_preference = _base_preference(
        expected_cost_shadow,
        arm="OURS_OS",
        action_projection=action_projection,
    )
    incumbent = os_preference.incumbent_candidate_id
    if os_preference.bounded_candidate_id == incumbent:
        return os_preference

    os_allocation = expected_cost_shadow.get("ours_os")
    full_allocation = expected_cost_shadow.get("ours_full")
    quote_arms = expected_cost_shadow.get("component_quotes") or {}
    quotes = quote_arms.get("OURS_FULL")
    if not all(
        isinstance(value, Mapping)
        for value in (os_allocation, full_allocation, quotes)
    ):
        raise ExpectedCostRecedingPolicyError(
            "OS or Full Pareto shadow is unavailable"
        )
    if str(full_allocation.get("current_candidate_id") or "") != incumbent:
        raise ExpectedCostRecedingPolicyError(
            "OS and Full shadows disagree on the incumbent"
        )

    def admitted_scores(allocation: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {
            str(item.get("candidate_id") or ""): item
            for item in allocation.get("scores") or ()
            if isinstance(item, Mapping) and item.get("admitted") is True
        }

    os_scores = admitted_scores(os_allocation)
    full_scores = admitted_scores(full_allocation)
    if incumbent not in os_scores or incumbent not in full_scores:
        raise ExpectedCostRecedingPolicyError(
            "Pareto shadow omits the incumbent"
        )
    os_current = _finite(
        "OS incumbent expected cost",
        os_scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )
    full_current = _finite(
        "Full incumbent expected cost",
        full_scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )
    option_surface = expected_cost_shadow.get("semantic_option_surface")
    option_scores = {}
    if isinstance(option_surface, Mapping):
        option_scores = {
            str(item.get("candidate_id") or ""): _finite(
                "semantic option readiness",
                item.get("semantic_option_min_readiness"),
                nonnegative=True,
            )
            for item in option_surface.get("scores") or ()
            if isinstance(item, Mapping)
        }
        if incumbent not in option_scores:
            raise ExpectedCostRecedingPolicyError(
                "semantic option surface omits the incumbent"
            )
    joint_descent = []
    for candidate in sorted(set(os_scores) & set(full_scores) & set(quotes)):
        if candidate == incumbent:
            continue
        os_cost = _finite(
            "OS candidate expected cost",
            os_scores[candidate]["expected_total_seconds"],
            nonnegative=True,
        )
        full_cost = _finite(
            "Full candidate expected cost",
            full_scores[candidate]["expected_total_seconds"],
            nonnegative=True,
        )
        os_improvement = os_current - os_cost
        full_improvement = full_current - full_cost
        semantic_option_gain = (
            0.0
            if not option_scores
            else option_scores.get(candidate, float("-inf"))
            - option_scores[incumbent]
        )
        semantic_option_tied = math.isclose(
            semantic_option_gain, 0.0, rel_tol=1e-12, abs_tol=1e-12
        )
        semantic_descent = (
            semantic_option_gain > 0.0
            or (semantic_option_tied and full_improvement > 0.0)
        )
        priority_classification = str(
            full_scores[candidate].get(
                "continuation_priority_classification"
            )
            or ""
        )
        if (
            os_improvement <= 0.0
            or not semantic_descent
            or math.isclose(
                os_improvement,
                0.0,
                rel_tol=1e-12,
                abs_tol=_COST_TIE_ABS_SECONDS,
            )
            or (
                semantic_option_tied
                and math.isclose(
                full_improvement,
                0.0,
                rel_tol=1e-12,
                abs_tol=_COST_TIE_ABS_SECONDS,
                )
            )
        ):
            continue
        movement = int(os_scores[candidate]["movement_bytes"])
        if movement <= 0:
            raise ExpectedCostRecedingPolicyError(
                "non-incumbent movement must be positive"
            )
        if (
            action_projection
            in {MINIMUM_BYTE_DESCENT_STEP, CONFIDENCE_BOUNDED_BYTE_PROBE}
            and _direction(quotes[candidate]) != os_preference.direction
            and priority_classification != ROBUST_DESCENT
        ):
            continue
        joint_descent.append(
            (
                candidate,
                os_cost,
                full_cost,
                movement,
                os_improvement,
                full_improvement,
                semantic_option_gain,
                option_scores.get(candidate, 0.0),
                priority_classification,
            )
        )

    if not joint_descent:
        return BoundedExpectedCostPreference(
            incumbent_candidate_id=incumbent,
            global_preferred_candidate_id=(
                os_preference.global_preferred_candidate_id
            ),
            bounded_candidate_id=incumbent,
            expected_improvement_seconds=0.0,
            movement_bytes=0,
            direction=_direction(quotes[incumbent]),
            semantic_veto=True,
            confidence_status=os_preference.confidence_status,
        )

    robust_joint_descent = [
        item for item in joint_descent if item[8] == ROBUST_DESCENT
    ]
    if robust_joint_descent:
        # Structural dominance is a partial order, not a weighted reward.
        # It therefore refines the OS-safe Pareto set before any cost tie-break.
        joint_descent = robust_joint_descent

    jointly_authorized = None
    if action_projection == CONFIDENCE_BOUNDED_BYTE_PROBE:
        os_authorized = str(
            _allocation(expected_cost_shadow, arm="OURS_OS").get(
                "authorized_candidate_id"
            )
            or ""
        )
        full_authorized = str(
            _allocation(expected_cost_shadow, arm="OURS_FULL").get(
                "authorized_candidate_id"
            )
            or ""
        )
        if os_authorized == full_authorized and os_authorized != incumbent:
            jointly_authorized = os_authorized
    # The semantic admission layer may have certified one bounded geometric
    # move as a ROBUST_DESCENT even while the point-estimate OS and Full
    # authorizers disagree.  Once that certificate is inside the joint
    # descent set, prefer it over the nearest-byte fallback; otherwise a
    # sustained queue can trigger many tiny resizes despite a public PL
    # interval already proving the larger move safe.
    robust_semantic_authorized = None
    if (
        str(full_allocation.get("status") or "")
        == "SEMANTIC_ROBUST_BOUNDED_PROBE"
    ):
        candidate = str(full_allocation.get("authorized_candidate_id") or "")
        if any(
            item[0] == candidate and item[8] == ROBUST_DESCENT
            for item in joint_descent
        ):
            robust_semantic_authorized = candidate
    semantic_option_preferred = str(
        full_allocation.get("semantic_option_preferred_candidate_id") or ""
    )
    if action_projection == DIRECT_FEASIBLE_GLOBAL_TARGET:
        selected = min(
            joint_descent,
            key=lambda item: (-item[7], item[2], item[1], item[3], item[0]),
        )
    elif semantic_option_preferred and any(
        item[0] == semantic_option_preferred for item in joint_descent
    ):
        # The option surface is already a lexicographic PL partial order.
        # Respect its selected safe endpoint instead of falling back to the
        # nearest byte edge or to a farther noisy point-cost optimum.
        selected = next(
            item for item in joint_descent if item[0] == semantic_option_preferred
        )
    elif robust_semantic_authorized is not None:
        selected = next(
            item for item in joint_descent if item[0] == robust_semantic_authorized
        )
    elif jointly_authorized is not None and any(
        item[0] == jointly_authorized for item in joint_descent
    ):
        selected = next(
            item for item in joint_descent if item[0] == jointly_authorized
        )
    else:
        selected = min(
            joint_descent,
            key=lambda item: (item[3], item[2], item[1], item[0]),
        )
    (
        candidate,
        _os_cost,
        _full_cost,
        movement,
        os_gain,
        full_gain,
        option_gain,
        _option_value,
        priority_classification,
    ) = selected
    semantic_counterdirection = bool(
        priority_classification == ROBUST_DESCENT
        and _direction(quotes[candidate]) != os_preference.direction
    )
    if semantic_option_preferred == candidate:
        confidence_status = "SEMANTIC_OPTION_LEXICOGRAPHIC_TARGET"
    elif robust_semantic_authorized == candidate:
        confidence_status = "ROBUST_SEMANTIC_BOUNDED_PROBE"
    elif semantic_counterdirection:
        confidence_status = "ROBUST_SEMANTIC_COUNTERDIRECTION_JOINT_DESCENT"
    elif jointly_authorized == candidate:
        confidence_status = "CONFIDENT_JOINT_GLOBAL_TARGET"
    elif action_projection == CONFIDENCE_BOUNDED_BYTE_PROBE:
        confidence_status = "UNCERTAIN_MINIMUM_BYTE_PROBE"
    else:
        confidence_status = os_preference.confidence_status
    return BoundedExpectedCostPreference(
        incumbent_candidate_id=incumbent,
        global_preferred_candidate_id=os_preference.global_preferred_candidate_id,
        bounded_candidate_id=candidate,
        expected_improvement_seconds=(
            os_gain if option_gain > 0.0 else min(os_gain, full_gain)
        ),
        movement_bytes=movement,
        direction=_direction(quotes[candidate]),
        confidence_status=confidence_status,
    )


def os_sanctioned_semantic_viability_preference(
    expected_cost_shadow: Mapping[str, Any],
    *,
    action_projection: str,
    require_realized_option_pareto: bool = True,
) -> BoundedExpectedCostPreference:
    """Select the best joint descent inside the semantic viability set.

    ``MAY_CALL`` denotes an unresolved continuation option, not two queues and
    not a branch probability.  The previous maximin rule maximized option
    readiness and therefore pinned a symmetric two-component workload at its
    byte midpoint.  Here semantics instead defines a viability set: every
    reachable alternative must retain strictly positive normalized elasticity
    above the CMM-declared minimum of its frozen byte domain.  Before the call
    target materializes this is only an option-feasibility floor.  Once both
    sides are live, a move may not reduce the worst continuation readiness of
    the incumbent.  OS still has to justify movement, and exact-return Full
    cost still has to descend.  Among those candidates Full cost is minimized,
    followed by OS cost and movement.

    Strict positivity is lattice-derived rather than a fitted readiness
    threshold.  When no semantic option surface exists, the rule reduces
    exactly to the ordinary OS/Full Pareto policy.
    """

    option_surface = expected_cost_shadow.get("semantic_option_surface")
    if not isinstance(option_surface, Mapping):
        return os_sanctioned_semantic_pareto_preference(
            expected_cost_shadow,
            action_projection=action_projection,
        )
    # The option surface never directs a preload.  It excludes only the
    # zero-readiness boundary of a declared, root-conserving continuation
    # alternative.  This remains useful before the target materializes: the
    # bytes stay with the currently selected OS/Full compromise, while one
    # lattice step of cross-component elasticity remains available.

    os_preference = _base_preference(
        expected_cost_shadow,
        arm="OURS_OS",
        action_projection=action_projection,
    )
    incumbent = os_preference.incumbent_candidate_id
    if os_preference.bounded_candidate_id == incumbent:
        return os_preference

    os_allocation = expected_cost_shadow.get("ours_os")
    full_allocation = expected_cost_shadow.get("ours_full")
    quote_arms = expected_cost_shadow.get("component_quotes") or {}
    quotes = quote_arms.get("OURS_FULL")
    if not all(
        isinstance(value, Mapping)
        for value in (os_allocation, full_allocation, quotes)
    ):
        raise ExpectedCostRecedingPolicyError(
            "OS or Full viability shadow is unavailable"
        )
    if str(full_allocation.get("current_candidate_id") or "") != incumbent:
        raise ExpectedCostRecedingPolicyError(
            "OS and Full shadows disagree on the incumbent"
        )

    def admitted_scores(allocation: Mapping[str, Any]) -> dict[str, Mapping[str, Any]]:
        return {
            str(item.get("candidate_id") or ""): item
            for item in allocation.get("scores") or ()
            if isinstance(item, Mapping) and item.get("admitted") is True
        }

    os_scores = admitted_scores(os_allocation)
    full_scores = admitted_scores(full_allocation)
    option_scores = {
        str(item.get("candidate_id") or ""): _finite(
            "semantic option readiness",
            item.get("semantic_option_min_readiness"),
            nonnegative=True,
        )
        for item in option_surface.get("scores") or ()
        if isinstance(item, Mapping)
    }
    if (
        incumbent not in os_scores
        or incumbent not in full_scores
        or incumbent not in option_scores
    ):
        raise ExpectedCostRecedingPolicyError(
            "semantic viability shadow omits the incumbent"
        )
    materialized_target_mass = _finite(
        "materialized MAY_CALL target mass",
        option_surface.get("materialized_target_mass", 0.0),
        nonnegative=True,
    )
    os_current = _finite(
        "OS incumbent expected cost",
        os_scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )
    full_current = _finite(
        "Full incumbent expected cost",
        full_scores[incumbent]["expected_total_seconds"],
        nonnegative=True,
    )

    viable_descent = []
    for candidate in sorted(
        set(os_scores) & set(full_scores) & set(option_scores) & set(quotes)
    ):
        if candidate == incumbent:
            continue
        os_cost = _finite(
            "OS candidate expected cost",
            os_scores[candidate]["expected_total_seconds"],
            nonnegative=True,
        )
        full_cost = _finite(
            "Full candidate expected cost",
            full_scores[candidate]["expected_total_seconds"],
            nonnegative=True,
        )
        os_gain = os_current - os_cost
        full_gain = full_current - full_cost
        # Zero is the boundary at which at least one semantically reachable
        # alternative receives only the CMM's minimum elastic allocation.
        semantically_viable = option_scores[candidate] > 0.0 and not math.isclose(
            option_scores[candidate], 0.0, rel_tol=1e-12, abs_tol=1e-12
        )
        realized_option_pareto = (
            not require_realized_option_pareto
            or materialized_target_mass <= 0.0
            or option_scores[candidate] > option_scores[incumbent]
            or math.isclose(
                option_scores[candidate],
                option_scores[incumbent],
                rel_tol=1e-12,
                abs_tol=1e-12,
            )
        )
        if (
            not semantically_viable
            or not realized_option_pareto
            or os_gain <= 0.0
            or full_gain <= 0.0
            or math.isclose(
                os_gain, 0.0, rel_tol=1e-12, abs_tol=_COST_TIE_ABS_SECONDS
            )
            or math.isclose(
                full_gain, 0.0, rel_tol=1e-12, abs_tol=_COST_TIE_ABS_SECONDS
            )
        ):
            continue
        movement = int(os_scores[candidate]["movement_bytes"])
        if movement <= 0:
            raise ExpectedCostRecedingPolicyError(
                "non-incumbent movement must be positive"
            )
        if (
            action_projection
            in {MINIMUM_BYTE_DESCENT_STEP, CONFIDENCE_BOUNDED_BYTE_PROBE}
            and _direction(quotes[candidate]) != os_preference.direction
        ):
            continue
        viable_descent.append(
            (candidate, full_cost, os_cost, movement, os_gain, full_gain)
        )

    if not viable_descent:
        return BoundedExpectedCostPreference(
            incumbent_candidate_id=incumbent,
            global_preferred_candidate_id=(
                os_preference.global_preferred_candidate_id
            ),
            bounded_candidate_id=incumbent,
            expected_improvement_seconds=0.0,
            movement_bytes=0,
            direction=_direction(quotes[incumbent]),
            semantic_veto=True,
            confidence_status=os_preference.confidence_status,
        )

    candidate, _full_cost, _os_cost, movement, os_gain, full_gain = min(
        viable_descent,
        key=lambda item: (item[1], item[2], item[3], item[0]),
    )
    return BoundedExpectedCostPreference(
        incumbent_candidate_id=incumbent,
        global_preferred_candidate_id=os_preference.global_preferred_candidate_id,
        bounded_candidate_id=candidate,
        expected_improvement_seconds=min(os_gain, full_gain),
        movement_bytes=movement,
        direction=_direction(quotes[candidate]),
        confidence_status=os_preference.confidence_status,
    )


@dataclass(frozen=True)
class RecedingExpectedCostDecision:
    tick: int
    incumbent_candidate_id: str
    global_preferred_candidate_id: str
    bounded_candidate_id: str
    expected_improvement_seconds: float
    transition_mean_seconds: float
    transition_upper_seconds: float
    uncertain_probe_amortized: bool
    uncertain_probe_trust_region_satisfied: bool
    uncertain_probe_movement_ceiling_bytes: int | None
    stable_cut_count: int
    required_stable_cuts: int
    evidence_gap_seconds: float | None
    maximum_evidence_gap_seconds: float
    dwell_elapsed_seconds: float | None
    action_projection: str
    full_action_rule: str
    semantic_veto: bool
    confidence_status: str
    semantic_direction: tuple[tuple[str, int], ...] | None
    semantic_direction_stable_cut_count: int
    semantic_direction_certificate_used: bool
    service_feasibility_recovery: bool
    status: str
    switching_cost_amortized: bool = True
    uncertain_full_semantic_support: bool = True

    @property
    def action_candidate_id(self) -> str | None:
        return (
            self.bounded_candidate_id
            if self.status == "RECEDING_SWITCH_AUTHORIZED"
            else None
        )

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.receding-expected-cost-decision.v3",
            "tick": self.tick,
            "incumbent_candidate_id": self.incumbent_candidate_id,
            "global_preferred_candidate_id": self.global_preferred_candidate_id,
            "bounded_candidate_id": self.bounded_candidate_id,
            "expected_improvement_seconds": self.expected_improvement_seconds,
            "transition_mean_seconds": self.transition_mean_seconds,
            "transition_upper_seconds": self.transition_upper_seconds,
            "uncertain_probe_amortized": self.uncertain_probe_amortized,
            "uncertain_probe_trust_region_satisfied": (
                self.uncertain_probe_trust_region_satisfied
            ),
            "uncertain_probe_movement_ceiling_bytes": (
                self.uncertain_probe_movement_ceiling_bytes
            ),
            "switching_cost_amortized": self.switching_cost_amortized,
            "uncertain_full_semantic_support": (
                self.uncertain_full_semantic_support
            ),
            "stable_cut_count": self.stable_cut_count,
            "required_stable_cuts": self.required_stable_cuts,
            "evidence_gap_seconds": self.evidence_gap_seconds,
            "maximum_evidence_gap_seconds": (self.maximum_evidence_gap_seconds),
            "dwell_elapsed_seconds": self.dwell_elapsed_seconds,
            "action_projection": self.action_projection,
            "full_action_rule": self.full_action_rule,
            "semantic_veto": self.semantic_veto,
            "confidence_status": self.confidence_status,
            "semantic_direction": (
                None
                if self.semantic_direction is None
                else [
                    {"component_id": component, "sign": sign}
                    for component, sign in self.semantic_direction
                ]
            ),
            "semantic_direction_stable_cut_count": (
                self.semantic_direction_stable_cut_count
            ),
            "semantic_direction_certificate_used": (
                self.semantic_direction_certificate_used
            ),
            "service_feasibility_recovery": (
                self.service_feasibility_recovery
            ),
            "status": self.status,
            "action_candidate_id": self.action_candidate_id,
            "objective": "MIN_EXPECTED_ROOT_FLOW_TIME_WITH_SWITCHING_COST",
            "trust_region": self.action_projection,
            "native_component_state_exposed": False,
        }


class RecedingExpectedCostPolicy:
    def __init__(
        self,
        *,
        required_stable_cuts: int = 2,
        minimum_dwell_seconds: float = 10.0,
        transition_mean_seconds: float = 0.0,
        maximum_evidence_gap_seconds: float = 5.0,
        action_projection: str = MINIMUM_BYTE_DESCENT_STEP,
        full_action_rule: str = FULL_GLOBAL_MINIMIZER,
        bound_repeated_uncertain_probes: bool = False,
    ) -> None:
        if (
            not isinstance(required_stable_cuts, int)
            or isinstance(required_stable_cuts, bool)
            or required_stable_cuts <= 0
        ):
            raise ExpectedCostRecedingPolicyError(
                "required_stable_cuts must be positive"
            )
        self.required_stable_cuts = required_stable_cuts
        self.minimum_dwell_seconds = _finite(
            "minimum dwell", minimum_dwell_seconds, nonnegative=True
        )
        self.transition_mean_seconds = _finite(
            "transition mean", transition_mean_seconds, nonnegative=True
        )
        self.maximum_evidence_gap_seconds = _finite(
            "maximum evidence gap",
            maximum_evidence_gap_seconds,
            nonnegative=True,
        )
        if action_projection not in {
            DIRECT_FEASIBLE_GLOBAL_TARGET,
            MINIMUM_BYTE_DESCENT_STEP,
            CONFIDENCE_BOUNDED_BYTE_PROBE,
        }:
            raise ExpectedCostRecedingPolicyError(
                "unknown action projection"
            )
        self.action_projection = action_projection
        if full_action_rule not in {
            FULL_GLOBAL_MINIMIZER,
            OS_SANCTIONED_SEMANTIC_GUARD,
            OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
            OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT,
            OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT,
        }:
            raise ExpectedCostRecedingPolicyError("unknown Full action rule")
        self.full_action_rule = full_action_rule
        self.bound_repeated_uncertain_probes = bool(
            bound_repeated_uncertain_probes
        )
        self._previous_tick: int | None = None
        self._previous_observed_at_monotonic_ns: int | None = None
        # Persistence belongs to the control intent (the signed byte-flow
        # direction), not to one ephemeral point on the CMM-provided byte
        # lattice.  Under load the currently feasible q4/q8 endpoint can
        # change from cut to cut as native residency becomes reclaimable.  A
        # candidate-id counter would reset in that case even though every cut
        # asks for the same component-to-component transfer.
        self._stable_target_direction: tuple[tuple[str, int], ...] | None = None
        self._stable_count = 0
        self._stable_semantic_direction: tuple[tuple[str, int], ...] | None = None
        self._stable_semantic_direction_count = 0
        self._committed_target: str | None = None
        self._committed_target_budget_vector: tuple[tuple[str, int], ...] | None = (
            None
        )
        self._last_action_finished_ns: int | None = None
        # A successful uncertain action establishes an empirical byte trust
        # region for that signed component-flow direction.  Until a later cut
        # becomes confidence-authorized, another uncertain action may repeat
        # but may not enlarge that step.  This prevents geometric candidate
        # lattices from turning q8 -> q16 -> q32 into an unbounded sequence of
        # increasingly speculative migrations.
        self._uncertain_probe_ceiling_by_direction: dict[
            tuple[tuple[str, int], ...], int
        ] = {}
        self._pending_probe: tuple[
            str, tuple[tuple[str, int], ...], int
        ] | None = None

    def mark_action_committed(
        self,
        *,
        target_candidate_id: str,
        finished_at_monotonic_ns: int,
        target_budget_bytes: Mapping[str, int] | None = None,
    ) -> None:
        if not target_candidate_id:
            raise ExpectedCostRecedingPolicyError("committed target is empty")
        if (
            not isinstance(finished_at_monotonic_ns, int)
            or isinstance(finished_at_monotonic_ns, bool)
            or finished_at_monotonic_ns <= 0
        ):
            raise ExpectedCostRecedingPolicyError("action finish time must be positive")
        if target_budget_bytes is None:
            committed_vector = None
        else:
            if not isinstance(target_budget_bytes, Mapping) or not target_budget_bytes:
                raise ExpectedCostRecedingPolicyError(
                    "committed target budget vector is empty"
                )
            committed_vector = tuple(
                sorted(
                    (str(component), int(value))
                    for component, value in target_budget_bytes.items()
                )
            )
            if any(not component or value < 0 for component, value in committed_vector):
                raise ExpectedCostRecedingPolicyError(
                    "committed target budgets must be nonnegative bytes"
                )
        self._committed_target = target_candidate_id
        self._committed_target_budget_vector = committed_vector
        self._last_action_finished_ns = finished_at_monotonic_ns
        if self._pending_probe is not None:
            confidence, direction, movement = self._pending_probe
            if confidence == "UNCERTAIN_MINIMUM_BYTE_PROBE":
                previous = self._uncertain_probe_ceiling_by_direction.get(
                    direction
                )
                self._uncertain_probe_ceiling_by_direction[direction] = (
                    movement if previous is None else min(previous, movement)
                )
            else:
                # A confidence-authorized action closes identification debt in
                # this direction, so a future operating phase starts a fresh
                # trust region rather than inheriting stale probe geometry.
                self._uncertain_probe_ceiling_by_direction.pop(direction, None)
        self._pending_probe = None
        self._stable_target_direction = None
        self._stable_count = 0
        self._stable_semantic_direction = None
        self._stable_semantic_direction_count = 0

    def mark_action_rejected(self) -> None:
        """Require fresh temporal evidence after a binding-time rejection."""

        self._stable_target_direction = None
        self._stable_count = 0
        self._stable_semantic_direction = None
        self._stable_semantic_direction_count = 0
        self._pending_probe = None

    def observe(
        self,
        *,
        tick: int,
        observed_at_monotonic_ns: int,
        expected_cost_shadow: Mapping[str, Any],
        arm: str,
    ) -> RecedingExpectedCostDecision:
        if not isinstance(tick, int) or isinstance(tick, bool) or tick <= 0:
            raise ExpectedCostRecedingPolicyError("tick must be positive")
        if self._previous_tick is not None and tick <= self._previous_tick:
            raise ExpectedCostRecedingPolicyError("ticks must increase")
        if (
            not isinstance(observed_at_monotonic_ns, int)
            or isinstance(observed_at_monotonic_ns, bool)
            or observed_at_monotonic_ns <= 0
        ):
            raise ExpectedCostRecedingPolicyError("observation time must be positive")
        if (
            self._previous_observed_at_monotonic_ns is not None
            and observed_at_monotonic_ns <= self._previous_observed_at_monotonic_ns
        ):
            raise ExpectedCostRecedingPolicyError("observation times must increase")
        os_allocation = expected_cost_shadow.get("ours_os")
        service_feasibility_recovery = bool(
            isinstance(os_allocation, Mapping)
            and os_allocation.get("status")
            == "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
        )
        if service_feasibility_recovery:
            # Component progress is a global invariant.  PL may rank safe
            # residencies after progress is restored, but it may not veto the
            # only public byte move that makes the incumbent service-feasible.
            preference = _base_preference(
                expected_cost_shadow,
                arm="OURS_OS",
                action_projection=DIRECT_FEASIBLE_GLOBAL_TARGET,
            )
        elif arm == "OURS_FULL" and self.full_action_rule in {
            OS_SANCTIONED_SEMANTIC_GUARD,
            OS_SANCTIONED_SEMANTIC_PARETO_DESCENT,
            OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT,
            OS_SANCTIONED_SEMANTIC_ELASTICITY_DESCENT,
        }:
            if self.full_action_rule == OS_SANCTIONED_SEMANTIC_GUARD:
                preference = os_sanctioned_semantic_guard_preference(
                    expected_cost_shadow,
                    action_projection=self.action_projection,
                )
            elif self.full_action_rule == OS_SANCTIONED_SEMANTIC_PARETO_DESCENT:
                preference = os_sanctioned_semantic_pareto_preference(
                    expected_cost_shadow,
                    action_projection=self.action_projection,
                )
            elif self.full_action_rule == OS_SANCTIONED_SEMANTIC_VIABILITY_DESCENT:
                preference = os_sanctioned_semantic_viability_preference(
                    expected_cost_shadow,
                    action_projection=self.action_projection,
                )
            else:
                preference = os_sanctioned_semantic_viability_preference(
                    expected_cost_shadow,
                    action_projection=self.action_projection,
                    require_realized_option_pareto=False,
                )
        else:
            preference = _base_preference(
                expected_cost_shadow,
                arm=arm,
                action_projection=self.action_projection,
            )
        evidence_gap_seconds = (
            None
            if self._previous_observed_at_monotonic_ns is None
            else (observed_at_monotonic_ns - self._previous_observed_at_monotonic_ns)
            / 1e9
        )
        fresh = (
            evidence_gap_seconds is None
            or evidence_gap_seconds <= self.maximum_evidence_gap_seconds
        )
        transition_upper_seconds = _finite(
            "transition upper",
            expected_cost_shadow.get("transition_upper_seconds", 0.0),
            nonnegative=True,
        )
        # An uncertain probe is useful only if its predicted service benefit
        # amortizes one conservative resize setup.  Otherwise repeated
        # minimum-page probes pay more control cost than they can recover and
        # do not identify a reusable offline response curve; hold until a
        # larger move becomes robust (or a true service-feasibility recovery
        # overrides cost).  Confident/semantic/liveness actions are unchanged.
        uncertain_probe_amortized = bool(
            preference.confidence_status != "UNCERTAIN_MINIMUM_BYTE_PROBE"
            or preference.expected_improvement_seconds
            > max(self.transition_mean_seconds, transition_upper_seconds)
        )
        uncertain_probe_movement_ceiling_bytes = (
            self._uncertain_probe_ceiling_by_direction.get(
                preference.direction
            )
            if self.bound_repeated_uncertain_probes
            and preference.confidence_status
            == "UNCERTAIN_MINIMUM_BYTE_PROBE"
            else None
        )
        uncertain_probe_trust_region_satisfied = bool(
            uncertain_probe_movement_ceiling_bytes is None
            or preference.movement_bytes
            <= uncertain_probe_movement_ceiling_bytes
        )
        # PL can refine which OS-safe candidate is preferred and can certify a
        # direction, but that does not make an ordinary resize free.  Every
        # non-liveness action must still recover a conservative switching
        # upper bound in the common objective unit.  The explicit
        # materialized-pressure response is the sole adaptive-control
        # exception: its synthetic credit is labelled as such and bounded by
        # public pressure persistence, a byte trust region, and fresh CMM
        # terminals rather than represented as a measured point-cost gain.
        materialized_pressure_response = isinstance(
            expected_cost_shadow.get("semantic_probe"), Mapping
        )
        switching_cost_amortized = bool(
            preference.service_feasibility_recovery
            or materialized_pressure_response
            or preference.expected_improvement_seconds
            > max(self.transition_mean_seconds, transition_upper_seconds)
        )
        semantic_direction = (
            _unique_robust_semantic_direction(
                expected_cost_shadow, arm="OURS_FULL"
            )
            if arm == "OURS_FULL"
            and self.full_action_rule == OS_SANCTIONED_SEMANTIC_PARETO_DESCENT
            else None
        )
        full_allocation = expected_cost_shadow.get("ours_full")
        full_confidently_authorizes_target = bool(
            isinstance(full_allocation, Mapping)
            and str(full_allocation.get("authorized_candidate_id") or "")
            == preference.bounded_candidate_id
        )
        # Ours-Full must use semantics as positive evidence, rather than
        # merely treating the absence of a semantic veto as permission to pay
        # for an OS identification probe.  A confidence-authorized Full quote
        # already contains that joint evidence.  Otherwise an uncertain OS
        # probe is admitted only when the independently robust semantic
        # direction agrees with the public byte-flow direction.  Confident OS
        # actions and service-feasibility recovery remain unchanged.
        uncertain_full_semantic_support = bool(
            not (
                arm == "OURS_FULL"
                and self.full_action_rule
                == OS_SANCTIONED_SEMANTIC_PARETO_DESCENT
                and preference.confidence_status
                == "UNCERTAIN_MINIMUM_BYTE_PROBE"
            )
            or full_confidently_authorizes_target
            or (
                semantic_direction is not None
                and preference.direction == semantic_direction
            )
        )
        if (
            semantic_direction is not None
            and fresh
            and semantic_direction == self._stable_semantic_direction
        ):
            self._stable_semantic_direction_count += 1
        elif semantic_direction is not None:
            self._stable_semantic_direction = semantic_direction
            self._stable_semantic_direction_count = 1
        else:
            self._stable_semantic_direction = None
            self._stable_semantic_direction_count = 0
        improving = bool(
            preference.bounded_candidate_id != preference.incumbent_candidate_id
            and uncertain_probe_amortized
            and uncertain_probe_trust_region_satisfied
            and uncertain_full_semantic_support
            and switching_cost_amortized
            and (
                preference.service_feasibility_recovery
                or preference.expected_improvement_seconds
                > self.transition_mean_seconds
            )
        )
        if (
            improving
            and fresh
            and preference.direction == self._stable_target_direction
        ):
            self._stable_count += 1
        elif improving:
            self._stable_target_direction = preference.direction
            self._stable_count = 1
        else:
            self._stable_target_direction = None
            self._stable_count = 0
        self._previous_tick = tick
        self._previous_observed_at_monotonic_ns = observed_at_monotonic_ns

        dwell = (
            None
            if self._last_action_finished_ns is None
            else (observed_at_monotonic_ns - self._last_action_finished_ns) / 1e9
        )
        incumbent_confirmed = self._committed_target is None or (
            preference.incumbent_candidate_id == self._committed_target
        )
        if (
            not incumbent_confirmed
            and self._committed_target_budget_vector is not None
            and _incumbent_budget_vector(
                expected_cost_shadow, arm=arm
            )
            == self._committed_target_budget_vector
        ):
            # Rebind only the public label.  The committed physical state is
            # already confirmed by an identical byte vector, so waiting for
            # an ephemeral adaptive-lattice id would deadlock the controller.
            self._committed_target = preference.incumbent_candidate_id
            incumbent_confirmed = True
        semantic_direction_certificate_used = bool(
            improving
            and preference.confidence_status
            == "ROBUST_SEMANTIC_COUNTERDIRECTION_JOINT_DESCENT"
            and semantic_direction is not None
            and preference.direction == semantic_direction
            and self._stable_semantic_direction_count
            >= self.required_stable_cuts
        )
        # The allocator's confidence gate already requires the selected target
        # to improve the incumbent under the component-provided uncertainty
        # bounds.  Requiring a second identical cut after both OS and Full (or
        # the selected arm alone) authorize that exact global target adds one
        # control period of queueing but no additional identification.  Keep
        # temporal persistence for uncertain probes and structural semantic
        # directions, whose evidence can legitimately change between cuts.
        confidence_authorized_target = preference.confidence_status in {
            "CONFIDENT_GLOBAL_TARGET",
            "CONFIDENT_JOINT_GLOBAL_TARGET",
        }
        if not incumbent_confirmed:
            status = "WAITING_FOR_COMMITTED_INCUMBENT"
        elif (
            preference.bounded_candidate_id
            != preference.incumbent_candidate_id
            and not uncertain_probe_trust_region_satisfied
        ):
            status = "WAITING_FOR_UNCERTAIN_PROBE_IDENTIFICATION"
        elif not improving:
            status = "RECEDING_HOLD"
        elif preference.service_feasibility_recovery:
            status = "RECEDING_SWITCH_AUTHORIZED"
        elif dwell is not None and dwell < self.minimum_dwell_seconds:
            status = "WAITING_FOR_IDENTIFICATION_DWELL"
        elif (
            self._stable_count < self.required_stable_cuts
            and not semantic_direction_certificate_used
            and not confidence_authorized_target
        ):
            status = "WAITING_FOR_TEMPORAL_PERSISTENCE"
        else:
            status = "RECEDING_SWITCH_AUTHORIZED"
        self._pending_probe = (
            (
                preference.confidence_status,
                preference.direction,
                preference.movement_bytes,
            )
            if status == "RECEDING_SWITCH_AUTHORIZED"
            else None
        )
        return RecedingExpectedCostDecision(
            tick=tick,
            incumbent_candidate_id=preference.incumbent_candidate_id,
            global_preferred_candidate_id=(preference.global_preferred_candidate_id),
            bounded_candidate_id=preference.bounded_candidate_id,
            expected_improvement_seconds=(preference.expected_improvement_seconds),
            transition_mean_seconds=self.transition_mean_seconds,
            transition_upper_seconds=transition_upper_seconds,
            uncertain_probe_amortized=uncertain_probe_amortized,
            uncertain_probe_trust_region_satisfied=(
                uncertain_probe_trust_region_satisfied
            ),
            uncertain_probe_movement_ceiling_bytes=(
                uncertain_probe_movement_ceiling_bytes
            ),
            switching_cost_amortized=switching_cost_amortized,
            uncertain_full_semantic_support=(
                uncertain_full_semantic_support
            ),
            stable_cut_count=self._stable_count,
            required_stable_cuts=self.required_stable_cuts,
            evidence_gap_seconds=evidence_gap_seconds,
            maximum_evidence_gap_seconds=self.maximum_evidence_gap_seconds,
            dwell_elapsed_seconds=dwell,
            action_projection=self.action_projection,
            full_action_rule=self.full_action_rule,
            semantic_veto=preference.semantic_veto,
            confidence_status=preference.confidence_status,
            semantic_direction=semantic_direction,
            semantic_direction_stable_cut_count=(
                self._stable_semantic_direction_count
            ),
            semantic_direction_certificate_used=(
                semantic_direction_certificate_used
            ),
            service_feasibility_recovery=(
                preference.service_feasibility_recovery
            ),
            status=status,
        )
