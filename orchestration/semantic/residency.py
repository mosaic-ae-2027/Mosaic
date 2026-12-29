"""Compile runtime-only AME frontier facts into opaque residency intents."""

from __future__ import annotations

from typing import Mapping, Sequence, Tuple

from ams import (
    SemanticResidencyIntent,
    make_opaque_scope_digest,
)
from orchestration.semantic.frontier import RuntimeFrontierCompilation


class FrontierResidencyIntentError(ValueError):
    pass


def compile_frontier_residency_intents(
    frontier: RuntimeFrontierCompilation,
    resource_scope_bindings: Mapping[str, Sequence[Mapping[str, object]]],
    *,
    semantic_epoch: int,
) -> Tuple[SemanticResidencyIntent, ...]:
    """Create intent only from the current materialized continuation graph.

    A suspended parent of a live materialized child has an eventual return
    edge and is therefore ``MUST/BLOCKS_FRONTIER`` across the child's
    request-free gaps.  This lifecycle obligation is deliberately distinct
    from predicting that the parent is the *immediate* next request.  Other
    suspended continuations are ``MAY/OFF_FRONTIER``.  No transition profile
    or future trajectory suffix is accepted by this interface.
    """

    if (
        not isinstance(semantic_epoch, int)
        or isinstance(semantic_epoch, bool)
        or semantic_epoch < 0
    ):
        raise FrontierResidencyIntentError("semantic_epoch must be nonnegative")
    component_by_scope = {}
    progress_by_scope = {}
    next_obligation_by_scope = {}
    for component_id, rows in resource_scope_bindings.items():
        if not isinstance(component_id, str) or not component_id:
            raise FrontierResidencyIntentError("component id must be nonempty")
        for row in rows:
            scope = row.get("backend_session_id")
            if not isinstance(scope, str) or not scope:
                raise FrontierResidencyIntentError(
                    "binding backend_session_id must be nonempty"
                )
            if scope in component_by_scope:
                raise FrontierResidencyIntentError(
                    "resource scope is bound more than once"
                )
            component_by_scope[scope] = component_id
            # A MAY scope is not a predicted future call.  It is nevertheless
            # useful to the local CMM when it has already made progress in the
            # current continuation: retaining a progressed prefix is a
            # component-local, best-effort cache hint.  The binding's
            # materialized-request ordinal is the only neutral progress signal
            # exposed at this boundary; no model/KV detail crosses to GMM.
            raw_progress = row.get("materialized_request_count", 0)
            if (
                not isinstance(raw_progress, int)
                or isinstance(raw_progress, bool)
                or raw_progress < 0
            ):
                raise FrontierResidencyIntentError(
                    "binding materialized_request_count must be nonnegative"
                )
            progress_by_scope[scope] = max(1, raw_progress)
            obligation = row.get("next_request_obligation", "MAY_RESUME")
            if obligation not in {"MAY_RESUME", "MUST_RESUME_AFTER_TOOL"}:
                raise FrontierResidencyIntentError(
                    "binding next_request_obligation is invalid"
                )
            next_obligation_by_scope[scope] = str(obligation)

    exact = dict(frontier.must_return_scope_live_values)
    attained = dict(frontier.must_return_scope_attained_progress)
    suspended = dict(frontier.private_scope_live_values)
    if not set(exact).issubset(suspended):
        raise FrontierResidencyIntentError(
            "exact-return scopes must be suspended residency scopes"
        )
    intents = []
    for scope, owner_weight in sorted(suspended.items()):
        component = component_by_scope.get(scope)
        if component is None:
            raise FrontierResidencyIntentError(
                "frontier scope has no current component binding"
            )
        exact_return = scope in exact
        must_local_resume = (
            next_obligation_by_scope.get(scope) == "MUST_RESUME_AFTER_TOOL"
        )
        weight = float(exact[scope] if exact_return else owner_weight)
        intents.append(
            SemanticResidencyIntent(
                component_instance_id=component,
                opaque_scope_digest=make_opaque_scope_digest(component, scope),
                lifecycle="SUSPENDED",
                return_class="MUST" if exact_return or must_local_resume else "MAY",
                frontier_relation=(
                    "BLOCKS_FRONTIER"
                    if exact_return
                    else "ON_FRONTIER"
                    if must_local_resume
                    else "OFF_FRONTIER"
                ),
                root_weight=weight,
                semantic_epoch=semantic_epoch,
                confidence=1.0,
                attained_progress_ordinal=(
                    int(attained.get(scope, 0))
                    if exact_return
                    else int(progress_by_scope.get(scope, 1))
                ),
            )
        )
    return tuple(intents)
