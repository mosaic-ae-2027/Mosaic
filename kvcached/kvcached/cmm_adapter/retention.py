"""Lower live AMS intents into KVCached-private retention plans."""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

from ams import (
    SemanticResidencyIntent,
    make_opaque_scope_digest,
)
from cmm.retention import (
    PrivateRetentionAtom,
    PrivateSemanticRetentionPlan,
    lower_exact_semantic_retention_plan,
    make_empty_semantic_retention_plan,
)


class CMMSemanticRetentionLoweringError(ValueError):
    pass


def _round_up(value: int, unit: int) -> int:
    return 0 if value <= 0 else ((value + unit - 1) // unit) * unit


def _physical_state(
    state_stamp: Mapping[str, Any], component: str
) -> Mapping[str, Any]:
    """Accept either the protocol stamp or its embedded physical state.

    The live CMM boundary returns an ``ame.kvcached-cmm-state-stamp`` whose
    immutable physical snapshot is nested under ``physical_state``.  Keeping
    this normalization in the private lowerer avoids making its caller reach
    into a CMM-native schema and also preserves the direct physical-state form
    used by offline/unit-test adapters.
    """

    outer_component = str(state_stamp.get("component_instance_id") or "")
    if outer_component != component:
        raise CMMSemanticRetentionLoweringError("CMM state component mismatch")
    nested = state_stamp.get("physical_state")
    if nested is None:
        return state_stamp
    if not isinstance(nested, Mapping):
        raise CMMSemanticRetentionLoweringError(
            "CMM stamp physical state must be a mapping"
        )
    if str(nested.get("component_instance_id") or "") != component:
        raise CMMSemanticRetentionLoweringError("CMM physical state component mismatch")
    outer_digest = str(state_stamp.get("physical_state_digest") or "")
    nested_digest = str(nested.get("physical_state_digest") or "")
    if outer_digest and nested_digest and outer_digest != nested_digest:
        raise CMMSemanticRetentionLoweringError(
            "CMM stamp physical state digest mismatch"
        )
    return nested


def _geometry(state: Mapping[str, Any]) -> tuple[int, int, int]:
    geometry = state.get("geometry") or {}
    tokens_per_group = int(geometry.get("tokens_per_page_group") or 0)
    page_group_bytes = int(geometry.get("page_group_bytes") or 0)
    if tokens_per_group <= 0 or page_group_bytes <= 0:
        raise CMMSemanticRetentionLoweringError(
            "CMM state has no valid byte/token geometry"
        )
    if page_group_bytes % tokens_per_group:
        raise CMMSemanticRetentionLoweringError(
            "CMM page-group bytes are not token divisible"
        )
    return tokens_per_group, page_group_bytes, page_group_bytes // tokens_per_group


def _service_reserve_tokens(
    *,
    state: Mapping[str, Any],
    bindings: Sequence[Mapping[str, Any]],
    submitted_generation_bound_tokens: int,
    tokens_per_page_group: int,
) -> int:
    declared_bound = int(submitted_generation_bound_tokens)
    if declared_bound < 0:
        raise CMMSemanticRetentionLoweringError(
            "submitted generation bound must be nonnegative"
        )
    memory = state.get("memory") or {}
    mandatory_locked = memory.get("mandatory_service_locked_token_blocks")
    if (
        isinstance(mandatory_locked, int)
        and not isinstance(mandatory_locked, bool)
        and mandatory_locked >= 0
    ):
        shared = memory.get("cross_session_shared_unique_resident_tokens")
        shared_reserve = (
            int(shared)
            if isinstance(shared, int) and not isinstance(shared, bool) and shared >= 0
            else 0
        )
        # Keep one complete admission quantum ahead of semantic retention.
        # Otherwise each completed running request lowers the native lock
        # count and the exact allocator immediately refills that space with
        # soft protection, leaving a non-empty queue unable to form the next
        # batch.  The component reports prefix-aware incremental demand; the
        # maximum makes every already-queued request locally admissible even
        # when the native session policy reorders the queue.  Only the lowered
        # byte reserve crosses the CMM/GMM boundary.
        pending_admission_quantum = max(
            (
                max(0, int(row.get("admission_demand_tokens") or 0))
                for row in (state.get("pending_requests") or ())
                if isinstance(row, Mapping)
            ),
            default=0,
        )
        # Atoms are charged by physically exclusive bytes.  Reserve the
        # deduplicated shared closure once so protecting any terminal path
        # cannot consume an unpriced common prefix.  It may overlap native
        # mandatory locks; that conservative one-copy over-reserve is bounded
        # and preserves admission safety without per-node identities.
        return _round_up(
            mandatory_locked + shared_reserve + pending_admission_quantum,
            tokens_per_page_group,
        )

    # Backward-compatible fallback for CMM adapters that have not yet split
    # mandatory native locks from preemptible semantic locks.
    request_bounds = [
        max(0, int(row.get("input_tokens") or 0))
        + max(
            declared_bound,
            max(
                0,
                int(row.get("requested_generation_bound_tokens") or 0),
            ),
        )
        for key in ("running_requests", "pending_requests")
        for row in (state.get(key) or ())
    ]
    # Suspended continuation bytes are the retention atoms themselves.  They
    # must not also be charged as hypothetical service demand: doing so counts
    # the same context twice and can make every useful atom infeasible.  Only
    # requests already admitted by this CMM are mandatory service occupancy at
    # the current cut.  When there is no admitted request, the private CMM may
    # use the full target for live residency and releases protection at the
    # next request handoff before native admission runs.
    active_bound = max(request_bounds, default=0)
    return _round_up(active_bound, tokens_per_page_group)


def _recovery_prior(priors: Mapping[tuple[str, str, str], Any], component: str) -> Any:
    for recovery_class in (
        "DISCARD_ONLY",
        "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK",
    ):
        prior = priors.get((component, recovery_class, "TOKENS"))
        if prior is not None:
            return prior
    raise CMMSemanticRetentionLoweringError(
        f"component {component} has no token recovery prior"
    )


def estimate_latent_semantic_recovery_debt(
    *,
    component_instance_id: str,
    target_budget_bytes: int,
    state: Mapping[str, Any],
    bindings: Sequence[Mapping[str, Any]],
    intents: Sequence[SemanticResidencyIntent],
    recovery_priors: Mapping[tuple[str, str, str], Any],
    submitted_generation_bound_tokens: int,
) -> float:
    """Estimate recovery debt for exact scopes absent from physical residency.

    A retention plan can lock only state that is currently resident.  If an
    exact parent continuation has already been evicted, the old planner
    silently omitted it and consequently reported zero semantic debt to the
    GMM.  That makes the semantic signal arrive after the useful decision
    point: the allocator has no reason to give the component enough capacity
    to retain the continuation before it is evicted.

    This helper is a *quote-only* lowerer.  It uses logical materialized
    context extent from the AMS binding and the CMM's private recovery prior,
    but returns only a component-neutral recovery-seconds scalar.  It never
    creates a protection lock or exposes a scope identity.  Resident scopes
    remain accounted for by ``lower_live_cmm_semantic_retention_plan``; only
    scopes with no exclusive resident tokens are included here, avoiding
    double counting.
    """

    component = str(component_instance_id)
    if not component:
        raise CMMSemanticRetentionLoweringError("component id must be nonempty")
    state = _physical_state(state, component)
    tokens_per_group, page_group_bytes, token_bytes = _geometry(state)
    reserve_tokens = _service_reserve_tokens(
        state=state,
        bindings=bindings,
        submitted_generation_bound_tokens=submitted_generation_bound_tokens,
        tokens_per_page_group=tokens_per_group,
    )
    reserve_bytes = min(
        int(target_budget_bytes),
        _round_up(reserve_tokens, tokens_per_group)
        // tokens_per_group
        * page_group_bytes,
    )
    binding_by_digest = {
        make_opaque_scope_digest(component, str(row["backend_session_id"])): row
        for row in bindings
        if row.get("backend_session_id")
    }
    pending_by_scope: dict[str, int] = {}
    for row in (state.get("pending_requests") or ()):
        scope = str(row.get("resource_scope_id") or "")
        if scope:
            digest = make_opaque_scope_digest(component, scope)
            pending_by_scope[digest] = pending_by_scope.get(digest, 0) + 1
    # A queued request is not represented as a suspended frontier lease: from
    # the PL perspective its continuation is already materialized and waiting
    # for admission.  Nevertheless, evicting its resident prefix before the
    # scheduler admits it destroys the very session locality that the PL
    # exposed.  Synthesize a *private, opportunistic* MAY atom for pending-only
    # scopes.  Running scopes are excluded because their native request lock is
    # already part of the service reserve.  The GMM sees none of these scope
    # identities; they only constrain this component's local retention plan.
    running_by_scope = {
        make_opaque_scope_digest(component, str(row["resource_scope_id"]))
        for row in (state.get("running_requests") or ())
        if row.get("resource_scope_id")
    }
    binding_by_digest = {
        make_opaque_scope_digest(component, str(row["backend_session_id"])): row
        for row in bindings
        if row.get("backend_session_id")
    }
    resident_by_scope = {
        make_opaque_scope_digest(component, str(row["resource_scope_id"])): max(
            0, int(row.get("exclusive_resident_tokens") or 0)
        )
        for row in (state.get("sessions") or ())
        if row.get("resource_scope_id")
    }
    prior = _recovery_prior(recovery_priors, component)
    atoms: list[PrivateRetentionAtom] = []
    physical_digest = str(state.get("physical_state_digest") or "")
    if len(physical_digest) != 64:
        raise CMMSemanticRetentionLoweringError(
            "CMM state has no physical state digest"
        )
    for intent in intents:
        if (
            intent.component_instance_id != component
            or intent.lifecycle != "SUSPENDED"
            or intent.return_class != "MUST"
            or intent.frontier_relation not in {"BLOCKS_FRONTIER", "ON_FRONTIER"}
            or intent.opaque_scope_digest not in binding_by_digest
            or resident_by_scope.get(intent.opaque_scope_digest, 0) > 0
        ):
            continue
        binding = binding_by_digest[intent.opaque_scope_digest]
        logical_tokens = max(0, int(binding.get("last_completed_context_tokens") or 0))
        if logical_tokens <= 0:
            continue
        resident_tokens = _round_up(logical_tokens, tokens_per_group)
        recovery_seconds, _ = prior.predict(logical_tokens)
        atoms.append(
            PrivateRetentionAtom(
                component_instance_id=component,
                opaque_scope_digest=intent.opaque_scope_digest,
                resident_bytes=resident_tokens * token_bytes,
                recovery_seconds=float(recovery_seconds),
                root_weight=float(intent.root_weight),
                lifecycle=intent.lifecycle,
                return_class=intent.return_class,
                frontier_relation=intent.frontier_relation,
                semantic_epoch=int(intent.semantic_epoch),
                physical_state_digest=physical_digest,
                attained_progress_ordinal=int(
                    intent.attained_progress_ordinal
                ),
                pending_request_count=int(pending_by_scope.get(intent.opaque_scope_digest, 0)),
            )
        )
    if not atoms:
        return 0.0
    plan = lower_exact_semantic_retention_plan(
        component_instance_id=component,
        target_budget_bytes=int(target_budget_bytes),
        service_reserve_bytes=reserve_bytes,
        atoms=tuple(atoms),
    )
    return max(0.0, float(plan.residual_recovery_seconds))


def lower_live_cmm_semantic_retention_plan(
    *,
    component_instance_id: str,
    target_budget_bytes: int,
    state: Mapping[str, Any],
    bindings: Sequence[Mapping[str, Any]],
    intents: Sequence[SemanticResidencyIntent],
    recovery_priors: Mapping[tuple[str, str, str], Any],
    submitted_generation_bound_tokens: int,
    semantic_epoch: int,
    include_opportunistic: bool = False,
    max_selected_scopes: int | None = None,
    incumbent_scope_digests: Sequence[str] = (),
    require_recovery_prior: bool = True,
) -> PrivateSemanticRetentionPlan:
    """Compile one exact, current-state retention plan for a CMM.

    The service reserve is the CMM's current non-preemptible native locked
    occupancy.  Semantic-only locks are explicitly excluded because they are
    the atoms being optimized.  Suspended contexts are therefore represented
    exactly once, and the envelope is rounded using this component's own
    allocation geometry.
    """

    component = str(component_instance_id)
    if not component:
        raise CMMSemanticRetentionLoweringError("component id must be nonempty")
    state = _physical_state(state, component)
    if (
        not isinstance(semantic_epoch, int)
        or isinstance(semantic_epoch, bool)
        or semantic_epoch < 0
    ):
        raise CMMSemanticRetentionLoweringError(
            "semantic epoch must be a nonnegative integer"
        )
    epoch_values = {item.semantic_epoch for item in intents}
    if epoch_values - {semantic_epoch}:
        raise CMMSemanticRetentionLoweringError("intent epochs are mixed")
    physical_digest = str(state.get("physical_state_digest") or "")
    tokens_per_group, page_group_bytes, token_bytes = _geometry(state)
    reserve_tokens = _service_reserve_tokens(
        state=state,
        bindings=bindings,
        submitted_generation_bound_tokens=submitted_generation_bound_tokens,
        tokens_per_page_group=tokens_per_group,
    )
    reserve_bytes = min(
        int(target_budget_bytes),
        _round_up(reserve_tokens, tokens_per_group)
        // tokens_per_group
        * page_group_bytes,
    )
    by_scope = {
        make_opaque_scope_digest(component, str(row["resource_scope_id"])): row
        for row in (state.get("sessions") or ())
        if row.get("resource_scope_id")
    }
    pending_by_scope: dict[str, int] = {}
    for row in (state.get("pending_requests") or ()):
        scope = str(row.get("resource_scope_id") or "")
        if scope:
            digest = make_opaque_scope_digest(component, scope)
            pending_by_scope[digest] = pending_by_scope.get(digest, 0) + 1
    # Keep the pending-session synthesis entirely inside the CMM-private
    # lowering boundary.  These indexes are deliberately derived from the
    # opaque backend session bindings and the native running set; the GMM only
    # receives the resulting aggregate retention/recovery quote.
    running_by_scope = {
        make_opaque_scope_digest(component, str(row["resource_scope_id"]))
        for row in (state.get("running_requests") or ())
        if row.get("resource_scope_id")
    }
    binding_by_digest = {
        make_opaque_scope_digest(component, str(row["backend_session_id"])): row
        for row in bindings
        if row.get("backend_session_id")
    }
    eligible_intents = [
        item
        for item in intents
        if item.component_instance_id == component
        and item.lifecycle == "SUSPENDED"
        and item.return_class == "MUST"
        and item.frontier_relation in {"BLOCKS_FRONTIER", "ON_FRONTIER"}
        and item.opaque_scope_digest in by_scope
    ]
    opportunistic_intents = [
        item
        for item in intents
        if include_opportunistic
        and item.component_instance_id == component
        and item.lifecycle == "SUSPENDED"
        and item.return_class == "MAY"
        and item.frontier_relation in {"ON_FRONTIER", "OFF_FRONTIER"}
        and item.opaque_scope_digest in by_scope
    ]
    if include_opportunistic:
        present = {
            item.opaque_scope_digest
            for item in (*eligible_intents, *opportunistic_intents)
        }
        for digest, pending_count in sorted(pending_by_scope.items()):
            if (
                digest in present
                or digest in running_by_scope
                or digest not in by_scope
                or digest not in binding_by_digest
                or pending_count <= 0
            ):
                continue
            binding = binding_by_digest[digest]
            obligation = str(binding.get("next_request_obligation") or "MAY_RESUME")
            if obligation not in {"MAY_RESUME", "MUST_RESUME_AFTER_TOOL"}:
                continue
            opportunistic_intents.append(
                SemanticResidencyIntent(
                    component_instance_id=component,
                    opaque_scope_digest=digest,
                    lifecycle="SUSPENDED",
                    return_class="MAY",
                    frontier_relation="ON_FRONTIER",
                    root_weight=1.0,
                    semantic_epoch=semantic_epoch,
                    confidence=0.5,
                    attained_progress_ordinal=max(
                        1, int(binding.get("materialized_request_count") or 0)
                    ),
                )
            )
    if not eligible_intents and not opportunistic_intents:
        return make_empty_semantic_retention_plan(
            component_instance_id=component,
            target_budget_bytes=int(target_budget_bytes),
            service_reserve_bytes=reserve_bytes,
            semantic_epoch=semantic_epoch,
            physical_state_digest=physical_digest,
        )

    # Exact lifecycle authority and recovery-cost calibration are separate.
    # Quote lowering requires a calibrated seconds model.  Private CMM
    # actuation may still honor a currently materialized MUST-resume fact
    # while that model is cold, but reports zero avoided/recovery seconds so
    # uncalibrated values can never influence the component-opaque GMM.
    prior = (
        _recovery_prior(recovery_priors, component)
        if require_recovery_prior
        else recovery_priors.get((component, "DISCARD_ONLY", "TOKENS"))
        or recovery_priors.get(
            (component, "HOST_ELIGIBLE_WITH_DISCARD_FALLBACK", "TOKENS")
        )
    )
    atoms = []
    optional_atoms = []
    for intent in (*eligible_intents, *opportunistic_intents):
        row = by_scope[intent.opaque_scope_digest]
        exclusive_tokens = max(0, int(row.get("exclusive_resident_tokens") or 0))
        shared_tokens = max(0, int(row.get("shared_resident_tokens") or 0))
        resident_path_tokens = max(0, int(row.get("resident_path_tokens") or 0))
        # The CMM realizes one retention atom by locking the scope's terminal
        # radix path, not just its exclusive leaf fragments. Charging only
        # ``exclusive_resident_tokens`` therefore understated the actual soft
        # lock by 3--4x on concurrent agent traces: the exact allocator could
        # certify a plan that later consumed the service reserve and stalled
        # admission. Use the complete locally observed lock footprint. Shared
        # ancestors may be charged by more than one atom; that is a safe
        # conservative bound for the additive knapsack and never exposes the
        # component's tree geometry to GMM.
        protection_tokens = max(
            resident_path_tokens,
            exclusive_tokens + shared_tokens,
        )
        if protection_tokens <= 0:
            continue
        resident_tokens = _round_up(protection_tokens, tokens_per_group)
        # Recovery value remains tied to physically unique state; conservative
        # lock accounting must not inflate the benefit side of the objective.
        # A terminal path can consist entirely of ancestors shared with other
        # sessions.  It still consumes protection capacity, but this atom owns
        # no unique state whose loss can be charged independently.  Recovery
        # profiles intentionally reject a zero extent, so represent the
        # conservative unique-state benefit directly instead of querying the
        # model with an invalid sample.
        if exclusive_tokens > 0 and prior is not None:
            recovery_seconds, _ = prior.predict(exclusive_tokens)
        else:
            recovery_seconds = 0.0
        if not math.isfinite(float(recovery_seconds)):
            raise CMMSemanticRetentionLoweringError(
                "recovery prior produced a non-finite cost"
            )
        atom = PrivateRetentionAtom(
            component_instance_id=component,
            opaque_scope_digest=intent.opaque_scope_digest,
            resident_bytes=resident_tokens * token_bytes,
            recovery_seconds=float(recovery_seconds),
            root_weight=float(intent.root_weight),
            lifecycle=intent.lifecycle,
            return_class=intent.return_class,
            frontier_relation=intent.frontier_relation,
            semantic_epoch=intent.semantic_epoch,
            physical_state_digest=physical_digest,
            attained_progress_ordinal=intent.attained_progress_ordinal,
            pending_request_count=int(pending_by_scope.get(intent.opaque_scope_digest, 0)),
        )
        if intent in eligible_intents:
            atoms.append(atom)
        else:
            optional_atoms.append(atom)
    if not atoms and not optional_atoms:
        return make_empty_semantic_retention_plan(
            component_instance_id=component,
            target_budget_bytes=int(target_budget_bytes),
            service_reserve_bytes=reserve_bytes,
            semantic_epoch=semantic_epoch,
            physical_state_digest=physical_digest,
        )
    return lower_exact_semantic_retention_plan(
        component_instance_id=component,
        target_budget_bytes=int(target_budget_bytes),
        service_reserve_bytes=reserve_bytes,
        atoms=tuple(atoms) + tuple(optional_atoms),
        opportunistic_atoms=tuple(optional_atoms),
        max_selected_scopes=max_selected_scopes,
        incumbent_scope_digests=incumbent_scope_digests,
    )
