#!/usr/bin/env python3
"""Publish component-opaque quotes for the online GMM.

The sidecar enables generic ServingInfo telemetry and asks each KVCached CMM
for scheduler-safe target previews.  It never writes a memory budget.  Native
KV state is retained only long enough to lower closed component quotes; the
persisted report contains no token groups or backend session identities.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import sys
import time
from collections import Counter, deque
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

from orchestration.io import atomic_write_json


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "gmm", REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))


def _max_semantic_retention_scopes() -> int | None:
    """Bound CMM semantic pins to preserve elasticity for later GMM moves."""

    raw = os.getenv("AME_CMM_RETENTION_MAX_SCOPES", "16").strip()
    try:
        value = int(raw)
    except (TypeError, ValueError):
        return 16
    return value if value > 0 else None

from kvcached.cmm_adapter.sampler import (  # noqa: E402
    OnlineCMMEndpoint,
    capture_online_cmm_state,
)
from ams.journal import (  # noqa: E402
    AppendOnlyOnlineSemanticEpochJournal,
    OnlineSemanticEpoch,
)
from orchestration.model_pair import (  # noqa: E402
    _connect_registry,
    _load_contract,
    experiment_candidates,
    experiment_components,
)
from cmm.budget_rate import (  # noqa: E402
    ObservedBudgetRate,
    interpolate_causal_budget_rate,
)
from cmm.service_rate import (  # noqa: E402
    estimate_causal_service_rate,
)
from kvcached.cmm_adapter.retention import (  # noqa: E402
    CMMSemanticRetentionLoweringError,
    estimate_latent_semantic_recovery_debt,
    lower_live_cmm_semantic_retention_plan,
)
from cmm.retention import (  # noqa: E402
    make_empty_semantic_retention_plan,
)
from cmm.quote import (  # noqa: E402
    OURS_FULL,
    OURS_OS,
    PrivateInterval,
)
from cmm.recovery_quote import (  # noqa: E402
    lower_component_recovery_risk_quote,
)
from orchestration.semantic.continuation_frontier import (  # noqa: E402
    compile_exact_return_alternatives,
)
from orchestration.semantic.frontier import (  # noqa: E402
    RuntimeFrontierError,
    compile_runtime_frontier,
)
from orchestration.semantic.residency import (  # noqa: E402
    compile_frontier_residency_intents,
)
from gmm.online.allocator import (  # noqa: E402
    ExpectedComponentCostQuote,
    ExpectedCostAllocatorError,
    ExpectedGlobalCostCandidate,
    rank_expected_cost_candidates,
)
from kvcached.cmm_adapter.state_quote import (  # noqa: E402
    build_kvcached_private_preview,
    close_discard_only_recovery_envelopes,
)
from kvcached.cmm_adapter.service_quote import (  # noqa: E402
    lower_kvcached_expected_service_cost,
)
from cmm.provider import (  # noqa: E402
    ComponentQuoteProvider,
    ComponentServiceQuoteCertificate,
)
from orchestration.component_quote_domain import (  # noqa: E402
    assemble_component_quote_domain,
    close_private_global_quote_domain,
)
from gmm.online.recourse import (  # noqa: E402
    MinimaxRecourseAllocatorError,
    OpaqueRecourseTransitionQuote,
    OpaqueSuccessorServiceQuote,
    rank_minimax_immediate_frontier_candidates,
)
from ams.effects import (  # noqa: E402
    compile_component_may_call_effects,
)
from orchestration.semantic.options import (  # noqa: E402
    SemanticOptionSurface,
    build_semantic_option_surface,
    compile_may_call_alternatives,
)
from cmm.recovery_cost import (  # noqa: E402
    close_discard_only_recovery_priors,
    load_recovery_cost_priors,
)
from gmm.online.pool import (  # noqa: E402
    ACTIVE,
    PREPARED,
    RECONCILIATION_REQUIRED,
    read_runtime_pool,
)
from cmm.transition import (  # noqa: E402
    QualifiedTransitionCostTable,
)
from cmm.recovery_artifact import (  # noqa: E402
    load_recovery_envelope_artifact,
)
from kvcached.cmm_adapter.serving import (  # noqa: E402
    BudgetedServingSnapshot,
    anonymous_service_work,
    budgeted_completed_work_windows,
)
from orchestration.io import canonical_digest  # noqa: E402
from kvcached.cmm_adapter.preview_lattice import (  # noqa: E402
    KVCachedPreviewLattice,
    capture_kvcached_candidate_preview_lattice,
)
from orchestration.quote_evaluator import (  # noqa: E402
    PrivateGlobalBudgetPreview,
    evaluate_budget_quotes,
)
from ams.beacon import (  # noqa: E402
    read_semantic_generation,
)
from kvcached.integration.sglang.ame_semantic_retention import (  # noqa: E402
    component_plan_filename,
)
from gmm.runtime_scaling import RuntimeBudgetVector  # noqa: E402
from gmm.types import ServingInfo  # noqa: E402


class OnlineQuoteControllerError(RuntimeError):
    pass


def _private_plan_incumbents(path: Path, component: str) -> tuple[str, ...]:
    """Read only opaque incumbents for CMM-local switching-cost ties."""

    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, TypeError, ValueError):
        return ()
    if (
        not isinstance(value, Mapping)
        or value.get("schema_version")
        != "ame.private-semantic-retention-plan.v1"
        or value.get("component_instance_id") != component
    ):
        return ()
    result = []
    for item in value.get("selected_scope_digests") or ():
        if not isinstance(item, str) or len(item) != 64:
            continue
        try:
            int(item, 16)
        except ValueError:
            continue
        result.append(item)
    return tuple(sorted(set(result)))


# The consumer intentionally evaluates only the newest coherent cut.
_ONLINE_SNAPSHOT_DECISIONS = 1


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def representative_candidates(
    candidates: Sequence[RuntimeBudgetVector],
    *,
    parent_component_id: str,
    profile: str = "representative",
) -> tuple[RuntimeBudgetVector, ...]:
    """Keep a source-defined multiscale byte domain in both directions.

    The first live smoke used the two extreme endpoints.  They were often
    physically unavailable once active pages pinned either donor, so the cut
    yielded no comparable quote.  One-quarter-span points are fixed from the
    candidate geometry before runtime and remain large enough to exercise
    eviction without turning the mechanism smoke into an endpoint-feasibility
    test.  The half-span point additionally makes moderate residency eviction
    observable without using the frequently infeasible endpoint.  The
    ``wide`` profile adds a nine-tenths-span quote (q32 in the frozen P96
    geometry) to measure whether the early smoke domain truncated semantic
    opportunity.  It changes only the side-effect-free quote domain; a
    receding executor still projects a global preference onto its nearest
    safe step.
    """

    fractions_by_profile = {
        "representative": (0.25, 0.5),
        "wide": (0.25, 0.5, 0.9),
    }
    if profile == "fixed_q8_q16":
        by_id = {item.candidate_id: item for item in candidates}
        required = {
            "control",
            "childward_q8",
            "childward_q16",
            "parentward_q8",
            "parentward_q16",
        }
        if not required.issubset(by_id):
            raise OnlineQuoteControllerError(
                "fixed q8/q16 profile is absent from the source-safe domain"
            )
        return tuple(by_id[key] for key in sorted(required))
    if profile == "r76b_runtime":
        # Reproduce the action scales of the current Full treatment
        # (r76b) without inheriting its P64 byte total.  qN is expressed in
        # each receiver's native allocation units, so this domain remains
        # valid when the runtime pool is 54 GiB or component page sizes differ.
        by_id = {item.candidate_id: item for item in candidates}
        required = {"control"}
        for direction in ("childward", "parentward"):
            required.add(direction)
            required.update(f"{direction}_q{units}" for units in (2, 4, 8))
        if not required.issubset(by_id):
            raise OnlineQuoteControllerError(
                "r76b runtime profile is absent from the source-safe domain"
            )
        return tuple(by_id[key] for key in sorted(required))
    if profile == "local_geometric_q16":
        # Keep every adjacent scale needed to walk out to q16 and, crucially,
        # to walk back after semantic pressure reverses.  The controller's
        # cumulative byte cap is the outer trust region; this profile only
        # avoids quoting remote q32+ endpoints that cannot be reached in the
        # current episode and that make scheduler-safe lattice capture costly.
        by_id = {item.candidate_id: item for item in candidates}
        required = {"control"}
        for direction in ("childward", "parentward"):
            required.add(direction)
            required.update(
                f"{direction}_q{units}" for units in (2, 4, 8, 16)
            )
        if not required.issubset(by_id):
            raise OnlineQuoteControllerError(
                "local q16 runtime profile is absent from the source-safe domain"
            )
        return tuple(by_id[key] for key in sorted(required))
    if profile == "local_geometric_q32":
        # Extend the reversible local domain one more scale only when the
        # current episode has exhausted q16.  The executor still enforces a
        # cumulative byte trust region, so this does not expose q64/q128
        # endpoint jumps from the old wide-domain experiment.
        by_id = {item.candidate_id: item for item in candidates}
        required = {"control"}
        for direction in ("childward", "parentward"):
            required.add(direction)
            required.update(
                f"{direction}_q{units}" for units in (2, 4, 8, 16, 32)
            )
        if not required.issubset(by_id):
            raise OnlineQuoteControllerError(
                "local q32 runtime profile is absent from the source-safe domain"
            )
        return tuple(by_id[key] for key in sorted(required))
    if profile == "local_geometric_q64":
        # Extend the reversible local domain to q64 for episodes that remain
        # saturated after q32.  This is still a component-neutral geometric
        # lattice; the executor's byte trust-region cap and public admission
        # floors remain the safety boundary.
        by_id = {item.candidate_id: item for item in candidates}
        required = {"control"}
        for direction in ("childward", "parentward"):
            required.add(direction)
            required.update(
                f"{direction}_q{units}" for units in (2, 4, 8, 16, 32, 64)
            )
        if not required.issubset(by_id):
            raise OnlineQuoteControllerError(
                "local q64 runtime profile is absent from the source-safe domain"
            )
        return tuple(by_id[key] for key in sorted(required))
    if profile == "local_geometric_q128":
        # Extend the local reversible lattice to q128 only after the q64
        # frontier remains saturated.  The byte trust-region and OS queue
        # safety gate still bound every individual live action.
        by_id = {item.candidate_id: item for item in candidates}
        required = {"control"}
        required.add("childward")
        required.update(
            f"childward_q{units}" for units in (2, 4, 8, 16, 32, 64, 128)
        )
        required.add("parentward")
        # The public admission floor can make the largest donor-safe parent
        # endpoint q110 rather than q128 for the heterogeneous live page
        # geometry.  Preserve every adjacent scale and use that source-safe
        # endpoint instead of rejecting the whole q128 profile.
        required.update(
            f"parentward_q{units}" for units in (2, 4, 8, 16, 32, 64, 110)
        )
        if not required.issubset(by_id):
            raise OnlineQuoteControllerError(
                "local q128 runtime profile is absent from the source-safe domain"
            )
        return tuple(by_id[key] for key in sorted(required))
    if profile in {"bounded_geometric", "adaptive_bounded_geometric"}:
        # A live incumbent may be at a public floor/ceiling, leaving only one
        # transfer direction (or no transfer direction at all).  This is a
        # valid terminal neighborhood, not a malformed quote domain: the
        # allocator should emit a HOLD from the incumbent until the public
        # frontier changes.  Bootstrap/offline domains still normally expose
        # both directions; runtime boundary handling must not fail closed
        # merely because one geometric ladder is empty.
        if len(candidates) < 1 or not any(
            item.candidate_id == "control" for item in candidates
        ):
            raise OnlineQuoteControllerError(
                "bounded geometric profile lacks an incumbent domain"
            )
        return tuple(sorted(candidates, key=lambda item: item.candidate_id))
    try:
        fractions = fractions_by_profile[profile]
    except KeyError as exc:
        raise OnlineQuoteControllerError(
            f"unexpected quote-domain profile: {profile}"
        ) from exc

    by_id = {item.candidate_id: item for item in candidates}
    if "control" not in by_id:
        raise OnlineQuoteControllerError("candidate domain lacks control")
    control_budget = by_id["control"].by_component[parent_component_id]
    lower = [
        item
        for item in candidates
        if item.by_component[parent_component_id] < control_budget
    ]
    upper = [
        item
        for item in candidates
        if item.by_component[parent_component_id] > control_budget
    ]
    if not lower or not upper:
        raise OnlineQuoteControllerError("candidate domain lacks one transfer direction")
    lower_span = control_budget - min(
        item.by_component[parent_component_id] for item in lower
    )
    upper_span = (
        max(item.by_component[parent_component_id] for item in upper) - control_budget
    )

    def nearest(
        rows: Sequence[RuntimeBudgetVector], target: float
    ) -> RuntimeBudgetVector:
        return min(
            rows,
            key=lambda item: (
                abs(item.by_component[parent_component_id] - target),
                item.candidate_id,
            ),
        )

    selected_rows = [by_id["control"]]
    for fraction in fractions:
        selected_rows.extend(
            (
                nearest(lower, control_budget - fraction * lower_span),
                nearest(upper, control_budget + fraction * upper_span),
            )
        )
    selected = {item.candidate_id: item for item in selected_rows}
    if len(selected) < 3:
        raise OnlineQuoteControllerError(
            "representative domain must contain current and both directions"
        )
    return tuple(selected[key] for key in sorted(selected))


def _materialized_epoch(epoch: OnlineSemanticEpoch, *, tick: int) -> Mapping[str, Any]:
    body = {
        "capture_id": f"online:{epoch.run_id}:{epoch.sequence}:{tick}",
        "semantic_run_id": epoch.run_id,
        "semantic_sequence": epoch.sequence,
        "semantic_generation": epoch.semantic_generation,
        "semantic_entry_digest": epoch.entry_digest,
        "resource_scope_bindings": epoch.resource_scope_bindings,
        "proxy_active_requests": epoch.proxy_active_requests,
        "controller_materialized_at_monotonic_ns": time.monotonic_ns(),
        "actuation": None,
    }
    return {**body, "materialized_digest": canonical_digest(body)}


def _materialized_os_cut(
    *, run_id: str, tick: int
) -> tuple[Mapping[str, Any], Mapping[str, Any]]:
    """Create a local physical-consistency cut without fabricating AMS state."""

    identity = {
        "run_id": run_id,
        "sequence": tick,
        "semantic_generation": 0,
        "entry_digest": canonical_digest(
            {"kind": "OS_CONTROL_CUT", "run_id": run_id, "sequence": tick}
        ),
    }
    body = {
        "capture_id": f"online-os:{run_id}:{tick}",
        "semantic_run_id": run_id,
        "semantic_sequence": tick,
        "semantic_generation": 0,
        "semantic_entry_digest": identity["entry_digest"],
        "resource_scope_bindings": {},
        "proxy_active_requests": (),
        "controller_materialized_at_monotonic_ns": time.monotonic_ns(),
        "actuation": None,
    }
    return identity, {**body, "materialized_digest": canonical_digest(body)}


def _component_states(
    capture: KVCachedPreviewLattice,
    observed: Mapping[str, Any],
) -> Mapping[str, Mapping[str, Any]]:
    if not capture.coherent:
        raise OnlineQuoteControllerError("private preview lattice is not coherent")
    result = {}
    for terminal in (observed.get("component_observations") or {}).values():
        stamp = terminal.get("state_stamp") if isinstance(terminal, Mapping) else None
        component = str((stamp or {}).get("component_instance_id") or "")
        if not component or component in result:
            raise OnlineQuoteControllerError("captured component state is malformed")
        result[component] = stamp
    return result


def _root_weights(
    bindings: Mapping[str, Sequence[Mapping[str, Any]]],
) -> Mapping[str, float]:
    roots = {
        str(row.get("root_id") or "") for rows in bindings.values() for row in rows
    }
    roots.discard("")
    return {root: 1.0 for root in sorted(roots)}


def _load_recovery_envelopes(paths: Sequence[Path]) -> Mapping[Any, Any]:
    result = {}
    for path in paths:
        artifact = load_recovery_envelope_artifact(path)
        overlap = set(result) & set(artifact.envelopes)
        if overlap:
            raise OnlineQuoteControllerError(
                f"duplicate recovery envelope keys: {sorted(overlap)}"
            )
        result.update(artifact.envelopes)
    return close_discard_only_recovery_envelopes(result)


def _load_recovery_priors(paths: Sequence[Path]) -> Mapping[Any, Any]:
    return close_discard_only_recovery_priors(load_recovery_cost_priors(paths))


def _recovery_risk_shadow(
    candidates: Sequence[PrivateGlobalBudgetPreview],
    intents: Sequence[Any],
    *,
    strict_shadow: Any,
) -> Mapping[str, Any]:
    """Persist only component-neutral expected-cost quotes.

    The semantically matched effect count is retained as an experiment-only
    mechanism audit from the private certificate.  It is explicitly absent
    from every quote that a future GMM may consume.
    """

    intents_by_component: dict[str, list[Any]] = {}
    for intent in intents:
        intents_by_component.setdefault(intent.component_instance_id, []).append(intent)
    public = {}
    any_nonzero_mean_delta = False
    for candidate in candidates:
        by_component = {}
        for preview in candidate.component_previews:
            component = preview.component_instance_id
            component_intents = tuple(intents_by_component.get(component, ()))
            os_quote = lower_component_recovery_risk_quote(
                preview, component_intents, arm=OURS_OS
            )
            full_quote = lower_component_recovery_risk_quote(
                preview, component_intents, arm=OURS_FULL
            )
            mean_delta = (
                None
                if os_quote.mean_seconds is None or full_quote.mean_seconds is None
                else full_quote.mean_seconds - os_quote.mean_seconds
            )
            risk_delta = (
                None
                if os_quote.risk_adjusted_seconds is None
                or full_quote.risk_adjusted_seconds is None
                else (full_quote.risk_adjusted_seconds - os_quote.risk_adjusted_seconds)
            )
            any_nonzero_mean_delta = any_nonzero_mean_delta or (
                mean_delta is not None and abs(mean_delta) > 1e-12
            )
            certificate = strict_shadow.certificates[candidate.candidate_id][OURS_FULL][
                component
            ]
            by_component[component] = {
                "ours_os": os_quote.to_mapping(),
                "ours_full": full_quote.to_mapping(),
                "full_minus_os": {
                    "mean_seconds": mean_delta,
                    "risk_adjusted_seconds": risk_delta,
                },
                "experiment_only_semantically_matched_effect_count": (
                    certificate.semantically_matched_effect_count
                ),
                "matched_effect_count_visible_to_allocator": False,
            }
        public[candidate.candidate_id] = by_component
    return {
        "schema_version": "ame.component-recovery-risk-shadow.v1",
        "candidate_quotes": public,
        "has_nonzero_mean_delta": any_nonzero_mean_delta,
        "visible_to_strict_interval_allocator": False,
        "native_recovery_class_exposed": False,
        "native_extent_exposed": False,
        "raw_scope_ids_exposed": False,
        "uses_future_observation": False,
        "actuation": None,
    }


def _shared_execution_work_mass(
    candidate: PrivateGlobalBudgetPreview,
) -> float:
    """Return anonymous current root-flow mass for transition accounting.

    Component work counters may describe the same agent roots at different
    stages, so summing them would double count a shared pipeline.  The maximum
    upper support is a component-neutral, conservative estimate of the roots
    whose completion time can be extended by a shared execution stall.
    """

    return max(
        1.0,
        *(float(preview.service_work.upper) for preview in candidate.component_previews),
    )


def _root_flow_transition_charge(
    preview: PrivateTargetBudgetPreview,
    *,
    shared_work_mass: float,
) -> float:
    """Close component-local wall time into the common root-seconds unit."""

    wall_seconds = float(preview.transition_seconds.upper)
    stall_fraction = float(preview.shared_execution_stall_fraction.upper)
    return wall_seconds * (
        1.0 + max(0.0, float(shared_work_mass) - 1.0) * stall_fraction
    )


def _expected_cost_shadow(
    candidates: Sequence[PrivateGlobalBudgetPreview],
    intents: Sequence[Any],
    *,
    service_certificates: Mapping[
        tuple[str, str] | tuple[str, str, str],
        ComponentServiceQuoteCertificate,
    ],
    transition_hysteresis_seconds: float,
    qualified_transition_upper_charged: bool = False,
    current_candidate_id: str = "control",
    recourse_successor_quotes: Sequence[OpaqueSuccessorServiceQuote] = (),
    recourse_transition_quotes: Sequence[OpaqueRecourseTransitionQuote] = (),
    semantic_option_surface: SemanticOptionSurface | None = None,
) -> Mapping[str, Any]:
    """Evaluate a common expected-cost model without authorizing an action.

    A qualified transition quote is a one-sided cost interval, not a point
    latency prediction.  Its upper endpoint is charged as conservative
    switching debt in candidate ranking.  The legacy no-profile path retains
    a common hysteresis solely for old mechanism-smoke compatibility.
    """

    intents_by_component: dict[str, list[Any]] = {}
    for intent in intents:
        intents_by_component.setdefault(intent.component_instance_id, []).append(intent)
    public_quotes: dict[str, dict[str, dict[str, Any]]] = {
        OURS_OS: {},
        OURS_FULL: {},
    }
    domains: dict[str, list[ExpectedGlobalCostCandidate]] = {
        OURS_OS: [],
        OURS_FULL: [],
    }
    for candidate in candidates:
        shared_work_mass = _shared_execution_work_mass(candidate)
        for arm in (OURS_OS, OURS_FULL):
            component_quotes = []
            public_by_component = {}
            for preview in candidate.component_previews:
                component = preview.component_instance_id
                service_key = (arm, candidate.candidate_id, component)
                fallback_service_key = (candidate.candidate_id, component)
                service = service_certificates.get(
                    service_key,
                    service_certificates.get(fallback_service_key),
                )
                if service is None:
                    raise OnlineQuoteControllerError("component service certificate is missing")
                service = service.quote
                recovery = lower_component_recovery_risk_quote(
                    preview,
                    tuple(intents_by_component.get(component, ())),
                    arm=arm,
                )
                expected_ready = service.available and recovery.available
                transition_charge = (
                    _root_flow_transition_charge(
                        preview,
                        shared_work_mass=shared_work_mass,
                    )
                    if qualified_transition_upper_charged
                    else 0.0
                )
                expected = ExpectedComponentCostQuote(
                    component_instance_id=component,
                    source_budget_bytes=preview.source_budget_bytes,
                    target_budget_bytes=preview.target_budget_bytes,
                    service_mean_seconds=(
                        service.mean_seconds if expected_ready else None
                    ),
                    service_uncertainty_seconds=(
                        service.uncertainty_seconds if expected_ready else None
                    ),
                    recovery_mean_seconds=(
                        recovery.mean_seconds if expected_ready else None
                    ),
                    recovery_uncertainty_seconds=(
                        recovery.uncertainty_seconds if expected_ready else None
                    ),
                    transition_mean_seconds=(
                        transition_charge if expected_ready else None
                    ),
                    transition_uncertainty_seconds=(0.0 if expected_ready else None),
                    comparison_uncertainty_seconds=(
                        math.sqrt(
                            float(service.comparison_uncertainty_seconds) ** 2
                            + float(recovery.uncertainty_seconds) ** 2
                        )
                        if expected_ready
                        else None
                    ),
                    semantic_epoch=preview.semantic_epoch,
                    physical_epoch=preview.physical_epoch,
                    current_frontier_horizon_censored=(
                        service.current_frontier_horizon_censored
                    ),
                    minimum_service_budget_bytes=(
                        service.minimum_service_budget_bytes
                    ),
                    feasible=(
                        preview.feasibility == "FEASIBLE"
                        and service.service_feasible
                    ),
                )
                component_quotes.append(expected)
                public_by_component[component] = expected.to_mapping()
            public_quotes[arm][candidate.candidate_id] = public_by_component
            domains[arm].append(
                ExpectedGlobalCostCandidate(
                    candidate_id=candidate.candidate_id,
                    pool_budget_bytes=candidate.pool_budget_bytes,
                    reserve_bytes=candidate.reserve_bytes,
                    quotes=tuple(component_quotes),
                )
            )
    allocations = {}
    effective_hysteresis_seconds = (
        0.0 if qualified_transition_upper_charged else transition_hysteresis_seconds
    )
    for arm in (OURS_OS, OURS_FULL):
        try:
            allocations[arm] = rank_expected_cost_candidates(
                domains[arm],
                current_candidate_id=current_candidate_id,
                hysteresis_seconds=effective_hysteresis_seconds,
                confidence_multiplier=1.0,
            )
        except ExpectedCostAllocatorError:
            allocations[arm] = None
    recourse_ready = bool(recourse_successor_quotes)
    if (
        recourse_ready
        and allocations[OURS_FULL] is not None
        and allocations[OURS_FULL].status
        != "SERVICE_FEASIBILITY_RECOVERY_REQUIRED"
    ):
        try:
            allocations[OURS_FULL] = rank_minimax_immediate_frontier_candidates(
                allocations[OURS_FULL],
                successor_quotes=recourse_successor_quotes,
            )
        except MinimaxRecourseAllocatorError:
            allocations[OURS_FULL] = None
    legacy_serialized_service_delta = any(
        len(key) == 3
        and key[0] == OURS_FULL
        and (OURS_OS, key[1], key[2]) in service_certificates
        and service_certificates[key].quote.mean_seconds
        != service_certificates[(OURS_OS, key[1], key[2])].quote.mean_seconds
        for key in service_certificates
    )
    available = all(item is not None for item in allocations.values())
    allocation_mappings = {
        arm: None if allocation is None else dict(allocation.to_mapping())
        for arm, allocation in allocations.items()
    }
    semantic_option_mapping = (
        None
        if semantic_option_surface is None
        else semantic_option_surface.to_mapping()
    )
    if semantic_option_mapping is not None and allocation_mappings[OURS_FULL]:
        option_scores = {
            str(row["candidate_id"]): dict(row)
            for row in semantic_option_mapping["scores"]
        }
        full = allocation_mappings[OURS_FULL]
        full["scores"] = [
            {
                **row,
                **option_scores.get(str(row["candidate_id"]), {}),
            }
            for row in full["scores"]
        ]
        full["semantic_option_preferred_candidate_id"] = (
            semantic_option_surface.preferred_candidate_id
        )
        full["semantic_option_order_is_lexicographic"] = True
    return {
        "schema_version": "ame.component-opaque-expected-cost-shadow.v1",
        "status": (
            "EXPECTED_COST_SHADOW_READY" if available else "EXPECTED_COST_MODEL_WARMING"
        ),
        "available": available,
        "component_quotes": public_quotes,
        # The reserve is a global accounting field, not component-native
        # state.  Publishing it lets semantic admission validate byte
        # conservation for heterogeneous local allocation units without
        # forcing every component budget vector to absorb fractional slack.
        "candidate_pool_accounting": {
            str(candidate.candidate_id): {
                "pool_budget_bytes": int(candidate.pool_budget_bytes),
                "reserve_bytes": int(candidate.reserve_bytes),
            }
            for candidate in candidates
        },
        "ours_os": allocation_mappings[OURS_OS],
        "ours_full": allocation_mappings[OURS_FULL],
        "semantic_option_surface": semantic_option_mapping,
        "preference_disagreement": bool(
            available
            and allocations[OURS_OS].preferred_candidate_id
            != allocations[OURS_FULL].preferred_candidate_id
        ),
        "authorization_disagreement": bool(
            available
            and allocations[OURS_OS].authorized_candidate_id
            != allocations[OURS_FULL].authorized_candidate_id
        ),
        "transition_model": (
            "QUALIFIED_COMPONENT_OPAQUE_ONE_SIDED_UPPER"
            if qualified_transition_upper_charged
            else "UNPROFILED_COMMON_SWITCH_HYSTERESIS"
        ),
        "transition_objective_term": (
            "CONSERVATIVE_UPPER_SECONDS_NOT_POINT_MEAN"
            if qualified_transition_upper_charged
            else "ZERO_WITH_COMMON_HYSTERESIS"
        ),
        "point_transition_latency_claimed": False,
        # Public fallback probes use this conservative action-level credit
        # while the qualified movement table is warming.  It is an upper
        # bound/hysteresis budget, not a point-latency claim.
        "transition_upper_seconds": float(transition_hysteresis_seconds),
        "transition_hysteresis_seconds": effective_hysteresis_seconds,
        "semantic_service_extension": (
            "MAY_CALL_MAXIMIN_NORMALIZED_BYTE_READINESS"
            if semantic_option_surface is not None
            else "SET_VALUED_MINIMAX_IMMEDIATE_FRONTIER_REGRET"
            if recourse_ready
            else (
                "EXACT_MUST_BLOCKING_SERIALIZED_SUCCESSOR_REQUEST_EQUIVALENTS"
                if legacy_serialized_service_delta
                else "NONE"
            )
        ),
        "semantic_branch_probabilities_used": False,
        "semantic_alternatives_are_additive": False,
        "recourse_successor_quote_count": len(recourse_successor_quotes),
        "recourse_transition_quote_count": len(recourse_transition_quotes),
        "semantic_option_alternative_count": (
            0
            if semantic_option_surface is None
            else semantic_option_surface.alternative_count
        ),
        "latent_work_visible_to_global_allocator": False,
        "uncertainty_role": "ACTION_CONFIDENCE_GATE_ONLY",
        "native_component_state_exposed": False,
        "actuation": None,
        "side_effects": False,
    }


def evaluate_component_quote_providers(
    candidates: Sequence[Any],
    providers: Sequence[ComponentQuoteProvider],
    intents: Sequence[Any],
    *,
    cut_monotonic_ns: int,
    transition_hysteresis_seconds: float,
    qualified_transition_upper_charged: bool = True,
    current_candidate_id: str = "control",
    recourse_successor_quotes: Sequence[OpaqueSuccessorServiceQuote] = (),
    recourse_transition_quotes: Sequence[OpaqueRecourseTransitionQuote] = (),
    semantic_option_surface: SemanticOptionSurface | None = None,
) -> Mapping[str, Any]:
    """Run the existing OS/Full allocator over closed heterogeneous CMM cuts.

    This is the extension point for non-KV components.  It performs no native
    dispatch: target budgets are grouped by component identity, each CMM
    lowers its own state, and the resulting byte/seconds certificates enter
    the same ``_expected_cost_shadow`` used by the multi-LLM controller.
    """

    domain = tuple(candidates)
    provider_rows = tuple(providers)
    if not domain or not provider_rows:
        raise OnlineQuoteControllerError(
            "candidate domain and CMM provider set must be nonempty"
        )
    by_component = {
        provider.component_instance_id: provider for provider in provider_rows
    }
    if len(by_component) != len(provider_rows):
        raise OnlineQuoteControllerError("CMM provider identity is duplicated")
    component_ids = set(domain[0].by_component)
    if set(by_component) != component_ids:
        raise OnlineQuoteControllerError(
            "candidate and CMM provider component sets differ"
        )
    targets = {
        component: tuple(
            sorted({int(candidate.by_component[component]) for candidate in domain})
        )
        for component in sorted(component_ids)
    }
    cuts = {
        component: by_component[component].quote_targets(
            targets[component], cut_monotonic_ns=cut_monotonic_ns
        )
        for component in sorted(component_ids)
    }
    previews, certificates = assemble_component_quote_domain(domain, cuts)
    return _expected_cost_shadow(
        previews,
        intents,
        service_certificates=certificates,
        transition_hysteresis_seconds=transition_hysteresis_seconds,
        qualified_transition_upper_charged=qualified_transition_upper_charged,
        current_candidate_id=current_candidate_id,
        recourse_successor_quotes=recourse_successor_quotes,
        recourse_transition_quotes=recourse_transition_quotes,
        semantic_option_surface=semantic_option_surface,
    )


def evaluate_closed_component_quote_domain(
    candidates: Sequence[PrivateGlobalBudgetPreview],
    intents: Sequence[Any],
    *,
    service_certificates: Mapping[
        tuple[str, str] | tuple[str, str, str],
        ComponentServiceQuoteCertificate,
    ],
    transition_hysteresis_seconds: float,
    qualified_transition_upper_charged: bool = False,
    current_candidate_id: str = "control",
    recourse_successor_quotes: Sequence[OpaqueSuccessorServiceQuote] = (),
    recourse_transition_quotes: Sequence[OpaqueRecourseTransitionQuote] = (),
    semantic_option_surface: SemanticOptionSurface | None = None,
) -> Mapping[str, Any]:
    """Route an already-lowered adapter surface through the provider API."""

    public_candidates, providers = close_private_global_quote_domain(
        candidates, service_certificates
    )
    cut_times = {
        preview.cut_monotonic_ns
        for candidate in candidates
        for preview in candidate.component_previews
    }
    if len(cut_times) != 1:
        raise OnlineQuoteControllerError(
            "closed component providers do not share a quote cut"
        )
    return evaluate_component_quote_providers(
        public_candidates,
        providers,
        intents,
        cut_monotonic_ns=next(iter(cut_times)),
        transition_hysteresis_seconds=transition_hysteresis_seconds,
        qualified_transition_upper_charged=qualified_transition_upper_charged,
        current_candidate_id=current_candidate_id,
        recourse_successor_quotes=recourse_successor_quotes,
        recourse_transition_quotes=recourse_transition_quotes,
        semantic_option_surface=semantic_option_surface,
    )


def _candidate_for_budgets(
    candidate_budgets: Mapping[str, Mapping[str, int]],
    budgets: Mapping[str, int],
) -> str:
    normalized = {str(component): int(value) for component, value in budgets.items()}
    matches = [
        candidate
        for candidate, target in candidate_budgets.items()
        if {str(component): int(value) for component, value in target.items()}
        == normalized
    ]
    if len(matches) != 1:
        raise OnlineQuoteControllerError(
            "runtime pool budget is not a unique member of the candidate domain"
        )
    return str(matches[0])


def runtime_incumbent_candidate_id(budgets: Mapping[str, int]) -> str:
    """Name an exact runtime vector that was not in the prior quote lattice.

    The action controller may conservatively downshift a desired GMM move to
    the farthest target currently certified by a CMM reclaim envelope.  Such
    a vector is a legitimate new incumbent even when it was not one of the
    sidecar's pre-action geometric points.  Give both processes a stable,
    component-opaque name derived only from the public byte vector so the
    next adaptive lattice can be rebuilt around it.
    """

    normalized = tuple(
        sorted((str(component), int(value)) for component, value in budgets.items())
    )
    if not normalized or any(value < 0 for _, value in normalized):
        raise OnlineQuoteControllerError("runtime incumbent budget vector is invalid")
    payload = json.dumps(normalized, separators=(",", ":")).encode("utf-8")
    return f"runtime-incumbent-{hashlib.sha256(payload).hexdigest()[:16]}"


def _runtime_pool_gate_status(status: str) -> str | None:
    """Map a non-active pool phase to an explicit sidecar wait state.

    ``PREPARED`` is the normal journal phase while the transaction
    coordinator is resizing components.  It is not a reconciliation failure,
    so the sidecar should not record a misleading tick exception.  A genuine
    ``RECONCILIATION_REQUIRED`` state remains visible as a hard safety state.
    """

    if status == ACTIVE:
        return None
    if status == PREPARED:
        return "WAITING_FOR_POOL_TRANSACTION"
    if status == RECONCILIATION_REQUIRED:
        return "POOL_RECONCILIATION_REQUIRED"
    return "POOL_NOT_ACTIVE"


def _semantic_lease_race(exc: BaseException) -> bool:
    """Recognize queue/lease overlap that is safe to retry next tick."""

    if not isinstance(exc, RuntimeFrontierError):
        return False
    return str(exc) in {
        "policy-visible request does not match a live AME component lease",
        "current event does not match a live lease",
    }


def _current_candidate_is_quotable(
    current_candidate_id: str, available_candidate_ids: set[str]
) -> bool:
    """Check quote support against the stateful incumbent, not bootstrap."""

    return current_candidate_id in available_candidate_ids


def _serving_mapping(value: ServingInfo) -> Mapping[str, Any]:
    return {
        "arrival_count": int(value.arrival_count),
        "completion_count": int(value.completion_count),
        "pending_count": int(value.pending_count),
        "in_flight_count": int(value.in_flight_count),
        "batch_count": int(value.batch_count),
        "last_batch_latency_us": int(value.last_batch_latency_us),
        "last_update_ts_us": int(value.last_update_ts_us),
    }


def _capture_public_without_private(
    capture: KVCachedPreviewLattice,
) -> Mapping[str, Any]:
    return capture.to_mapping()


def _frontier_public(frontier: Any) -> Mapping[str, Any]:
    """Persist only component-neutral control facts from the private IR."""

    return {
        "schema_version": "ams.runtime-frontier-public.v1",
        "progress_conservation_unit": "ROOT",
        "progress_mass": dict(frontier.pressure.progress_mass),
        "attained_request_mass": dict(frontier.attained_request_mass),
        "attained_request_mass_unit": (
            "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
        ),
        "active_root_mass": float(frontier.pressure.active_root_mass),
        "residency_mass": dict(frontier.residency_mass),
        "active_root_count": int(frontier.active_root_count),
        "active_continuation_count": int(frontier.active_continuation_count),
        "suspended_root_count": int(frontier.suspended_root_count),
        "suspended_continuation_count": int(frontier.suspended_continuation_count),
        "unmatched_physical_request_count": int(
            getattr(frontier, "unmatched_physical_request_count", 0)
        ),
        "exact_return_root_count": int(frontier.exact_return_root_count),
        "exact_return_root_mass": float(frontier.exact_return_root_mass),
        "exact_return_root_mass_by_edge": [
            {
                "source_component_id": source,
                "target_component_id": target,
                "root_mass": mass,
            }
            for source, target, mass in frontier.exact_return_root_mass_by_edge
        ],
        "must_return_root_mass_by_edge": [
            {
                "source_component_id": source,
                "target_component_id": target,
                "root_mass": mass,
            }
            for source, target, mass in frontier.must_return_root_mass_by_edge
        ],
        "realized_return_root_mass_by_edge": [
            {
                "source_component_id": source,
                "target_component_id": target,
                "root_mass": mass,
            }
            for source, target, mass in (
                frontier.realized_return_root_mass_by_edge
            )
        ],
        "must_return_attained_request_mass_by_edge": [
            {
                "source_component_id": source,
                "target_component_id": target,
                "attained_request_mass": mass,
            }
            for source, target, mass in (
                frontier.must_return_attained_request_mass_by_edge
            )
        ],
        "realized_return_attained_request_mass_by_edge": [
            {
                "source_component_id": source,
                "target_component_id": target,
                "attained_request_mass": mass,
            }
            for source, target, mass in (
                frontier.realized_return_attained_request_mass_by_edge
            )
        ],
        "semantic_digest": str(frontier.semantic_digest),
        "native_residency_units_exposed": False,
        "raw_scope_ids_exposed": False,
    }


def _publish_private_retention_plans(
    *,
    plan_dir: Path,
    current_budgets: Mapping[str, int],
    states: Mapping[str, Mapping[str, Any]],
    bindings: Mapping[str, Sequence[Mapping[str, Any]]],
    intents: Sequence[Any],
    recovery_priors: Mapping[tuple[str, str, str], Any],
    semantic_epoch: int,
    submitted_generation_bound_tokens: int,
) -> Mapping[str, Any]:
    plan_dir.mkdir(parents=True, exist_ok=True)
    summaries = {}
    for component, target in sorted(current_budgets.items()):
        lowering_error = None
        plan_path = plan_dir / component_plan_filename(component)
        incumbents = _private_plan_incumbents(plan_path, component)
        try:
            plan = lower_live_cmm_semantic_retention_plan(
                component_instance_id=component,
                target_budget_bytes=int(target),
                state=states[component],
                bindings=tuple(bindings.get(component) or ()),
                intents=intents,
                recovery_priors=recovery_priors,
                submitted_generation_bound_tokens=(
                    submitted_generation_bound_tokens
                ),
                semantic_epoch=semantic_epoch,
                include_opportunistic=True,
                max_selected_scopes=_max_semantic_retention_scopes(),
                incumbent_scope_digests=incumbents,
            )
        except CMMSemanticRetentionLoweringError as exc:
            # Retention is a private CMM optimization.  A missing recovery
            # calibration must not poison the public component quote or stop
            # the component-opaque GMM.  Publish a bound release-all plan so
            # the CMM drops stale semantic locks, and record the reason for
            # audit; a later tick can install the exact plan once calibration
            # becomes available.
            lowering_error = str(exc)
            physical = states[component].get("physical_state") or states[component]
            physical_digest = str(physical.get("physical_state_digest") or "")
            if len(physical_digest) != 64:
                # The exact lowerer would fail closed too; do not replace a
                # valid existing plan with an unverifiable artifact.
                summaries[component] = {
                    "status": "SKIPPED_MISSING_RECOVERY_PRIOR",
                    "lowering_error": lowering_error,
                    "raw_scope_ids_exposed": False,
                }
                continue
            plan = make_empty_semantic_retention_plan(
                component_instance_id=component,
                target_budget_bytes=int(target),
                service_reserve_bytes=0,
                semantic_epoch=semantic_epoch,
                physical_state_digest=physical_digest,
            )
        atomic_write_json(
            plan_path,
            plan.to_private_mapping(),
        )
        summaries[component] = {
            "target_budget_bytes": plan.target_budget_bytes,
            "service_reserve_bytes": plan.service_reserve_bytes,
            "retention_capacity_bytes": plan.retention_capacity_bytes,
            "selected_scope_count": len(plan.selected_scope_digests),
            "selected_resident_bytes": plan.selected_resident_bytes,
            "selected_avoided_recovery_seconds": (
                plan.selected_avoided_recovery_seconds
            ),
            "residual_recovery_seconds": plan.residual_recovery_seconds,
            "semantic_epoch": plan.semantic_epoch,
            "private_plan_digest": plan.plan_digest,
            "retained_incumbent_scope_count": len(
                set(plan.selected_scope_digests).intersection(incumbents)
            ),
            "raw_scope_ids_exposed": False,
        }
        if lowering_error is not None:
            summaries[component]["status"] = "RELEASE_ALL_MISSING_RECOVERY_PRIOR"
            summaries[component]["lowering_error"] = lowering_error
    return {
        "schema_version": "ame.private-retention-publication-summary.v1",
        "components": summaries,
        "raw_scope_ids_exposed": False,
        "future_trace_suffix_used": False,
        "branch_probability_used": False,
        "opportunistic_may_retention_enabled": True,
    }


def _candidate_semantic_recovery_debt(
    *,
    candidates: Sequence[Any],
    current_budgets: Mapping[str, int],
    states: Mapping[str, Mapping[str, Any]],
    bindings: Mapping[str, Sequence[Mapping[str, Any]]],
    intents: Sequence[Any],
    recovery_priors: Mapping[tuple[str, str, str], Any],
    submitted_generation_bound_tokens: int,
    service_horizon_seconds: float,
) -> tuple[Mapping[tuple[str, str], PrivateInterval], Mapping[str, Any]]:
    """Lower semantic residency debt for every candidate target.

    The CMM still owns all scope identities and native geometry.  This helper
    only returns a component-neutral seconds interval to the quote adapter;
    the selected scope set is never exposed to the GMM.  A target whose
    semantic reserve cannot be certified is conservatively assigned an
    unknown upper bound and is left to the normal physical feasibility gate.
    """

    debts: dict[tuple[str, str], PrivateInterval] = {}
    audit: dict[str, Any] = {}
    # Candidate ids are alternative global vectors, but many vectors reuse
    # the same component-local byte target. Retention lowering depends only on
    # (component, target) for this frozen semantic/physical cut. Compile it
    # once and fan out the opaque result instead of rescanning the same session
    # rows O(candidate count) times in one sidecar tick.
    lowered_targets: dict[
        tuple[str, int], tuple[PrivateInterval, Mapping[str, Any]]
    ] = {}
    for candidate in candidates:
        candidate_id = str(candidate.candidate_id)
        per_component: dict[str, Any] = {}
        for component, target in sorted(candidate.by_component.items()):
            key = (str(component), int(target))
            cached = lowered_targets.get(key)
            if cached is not None:
                debt, cached_audit = cached
                per_component[component] = {
                    **cached_audit,
                    "component_target_lowering_reused": True,
                }
                debts[(candidate_id, component)] = debt
                continue
            try:
                plan = lower_live_cmm_semantic_retention_plan(
                    component_instance_id=component,
                    target_budget_bytes=int(target),
                    state=states[component],
                    bindings=tuple(bindings.get(component) or ()),
                    intents=intents,
                    recovery_priors=recovery_priors,
                    submitted_generation_bound_tokens=(
                        submitted_generation_bound_tokens
                    ),
                    semantic_epoch=max(
                        (item.semantic_epoch for item in intents),
                        default=0,
                    ),
                    max_selected_scopes=_max_semantic_retention_scopes(),
                )
                residual = max(0.0, float(plan.residual_recovery_seconds))
                latent_residual = estimate_latent_semantic_recovery_debt(
                    component_instance_id=component,
                    target_budget_bytes=int(target),
                    state=states[component],
                    bindings=tuple(bindings.get(component) or ()),
                    intents=intents,
                    recovery_priors=recovery_priors,
                    submitted_generation_bound_tokens=(
                        submitted_generation_bound_tokens
                    ),
                )
                # The lowerer currently returns an online point estimate.  A
                # [0,residual] public interval preserves uncertainty rather
                # than pretending the recovery estimate is exact.  Latent
                # exact scopes are included here because a CMM cannot protect
                # them after they have already been evicted; without this
                # term the GMM receives zero semantic debt and cannot act
                # early enough to preserve them.
                total_residual = residual + latent_residual
                debt = PrivateInterval(0.0, total_residual)
                per_component[component] = {
                    "status": "SEMANTIC_DEBT_AVAILABLE",
                    "residual_recovery_seconds": total_residual,
                    "resident_residual_recovery_seconds": residual,
                    "latent_residual_recovery_seconds": latent_residual,
                    "retention_capacity_bytes": int(
                        plan.retention_capacity_bytes
                    ),
                    "component_target_lowering_reused": False,
                }
            except (CMMSemanticRetentionLoweringError, KeyError, ValueError) as exc:
                debt = PrivateInterval(0.0, float(service_horizon_seconds))
                per_component[component] = {
                    "status": "SEMANTIC_DEBT_UNKNOWN",
                    "error": f"{type(exc).__name__}: {exc}",
                    "component_target_lowering_reused": False,
                }
            lowered_targets[key] = (debt, per_component[component])
            debts[(candidate_id, component)] = debt
        audit[candidate_id] = per_component
    return debts, audit


def _load_program_may_call_effects(
    contract: Mapping[str, Any], path: Path | None
) -> tuple[Any, ...]:
    if path is None:
        return ()
    declaration = json.loads(path.read_text(encoding="utf-8"))
    workload = contract.get("phase_0_no_action_workload") or {}
    raw_engine_path = workload.get("engine_config")
    if not isinstance(raw_engine_path, str) or not raw_engine_path:
        raise OnlineQuoteControllerError(
            "program effects require the deployment engine config"
        )
    engine_path = Path(raw_engine_path)
    if not engine_path.is_absolute():
        engine_path = REPO / engine_path
    engine = json.loads(engine_path.read_text(encoding="utf-8"))
    engines = engine.get("engines") or {}
    role_routes = engine.get("roles") or {}
    role_to_component = {}
    for role, endpoint in role_routes.items():
        binding = engines.get(endpoint)
        if not isinstance(binding, Mapping):
            raise OnlineQuoteControllerError("role route references a missing engine")
        component = binding.get("component_id")
        if not isinstance(component, str) or not component:
            raise OnlineQuoteControllerError("routed engine has no component identity")
        role_to_component[str(role)] = component
    return compile_component_may_call_effects(
        declaration,
        role_to_component=role_to_component,
    )


def control(
    *,
    contract_path: Path,
    mode: str,
    run_id: str,
    output: Path,
    semantic_journal_path: Path,
    generation_beacon_path: Path,
    recovery_calibration_paths: Sequence[Path],
    timeout_s: float,
    control_interval_s: float,
    serving_sample_interval_ms: int,
    service_horizon_s: float,
    transition_upper_s: float,
    physical_rate_lower: float,
    physical_rate_upper: float,
    runtime_pool_journal_path: Path | None = None,
    quote_domain_profile: str = "representative",
    minimum_component_budget_bytes: int | None = None,
    semantic_retention_plan_dir: Path | None = None,
    submitted_generation_bound_tokens: int = 16384,
    program_effects_path: Path | None = None,
    semantic_input_enabled: bool = True,
) -> Mapping[str, Any]:
    if (
        min(
            timeout_s,
            control_interval_s,
            service_horizon_s,
            physical_rate_lower,
        )
        <= 0.0
    ):
        raise ValueError("online timing/rate values must be positive")
    if transition_upper_s < 0.0 or physical_rate_upper < physical_rate_lower:
        raise ValueError("online transition/rate bounds are invalid")
    if submitted_generation_bound_tokens < 0:
        raise ValueError("submitted generation bound must be nonnegative")
    if minimum_component_budget_bytes is not None:
        if (
            isinstance(minimum_component_budget_bytes, bool)
            or int(minimum_component_budget_bytes) <= 0
        ):
            raise ValueError("minimum component budget must be positive")
    started_ns = time.monotonic_ns()
    deadline = time.monotonic() + timeout_s
    contract = _load_contract(contract_path)
    if not semantic_input_enabled and (
        program_effects_path is not None or semantic_retention_plan_dir is not None
    ):
        raise ValueError("OS-only quote capture cannot consume AMS effects or retention")
    program_may_call_effects = (
        _load_program_may_call_effects(contract, program_effects_path)
        if semantic_input_enabled
        else ()
    )
    transition_table: QualifiedTransitionCostTable | None = None
    components = experiment_components(contract, mode, run_id)
    minimum_budget_by_component = {
        str(item["component_id"]): int(minimum_component_budget_bytes)
        for item in components.values()
    } if minimum_component_budget_bytes is not None else {}
    attached_pool = (
        read_runtime_pool(runtime_pool_journal_path, require_active=True)
        if runtime_pool_journal_path is not None
        and runtime_pool_journal_path.is_file()
        else None
    )
    all_candidates = experiment_candidates(
        contract,
        components,
        candidate_domain="geometric",
        runtime_pool=(None if attached_pool is None else attached_pool.to_mapping()),
        minimum_budget_bytes_by_component=minimum_budget_by_component,
    )
    candidates = representative_candidates(
        all_candidates,
        parent_component_id=str(components["parent"]["component_id"]),
        profile=quote_domain_profile,
    )
    adaptive_quote_domain = quote_domain_profile == "adaptive_bounded_geometric"
    candidate_budgets = {
        item.candidate_id: {
            str(component): int(budget)
            for component, budget in item.by_component.items()
        }
        for item in candidates
    }
    fixed_pool_bytes = int(
        attached_pool.pool_budget_bytes
        if attached_pool is not None
        else contract["phase_0_initialization_calibration"]["fixed_total_bytes"]
    )
    candidate_byte_accounting = {
        item.candidate_id: {
            "component_budget_sum_bytes": sum(item.by_component.values()),
            "reserve_bytes": (fixed_pool_bytes - sum(item.by_component.values())),
            "accounted_pool_bytes": fixed_pool_bytes,
            "matches_fixed_pool_bytes": (
                sum(item.by_component.values()) <= fixed_pool_bytes
            ),
        }
        for item in candidates
    }
    current_budgets = dict(candidate_budgets["control"])
    current_candidate_id = "control"
    pool_bytes = fixed_pool_bytes
    endpoints = tuple(
        OnlineCMMEndpoint(
            name=role,
            ipc_name=str(item["ipc_name"]),
            component_instance_id=str(item["component_id"]),
        )
        for role, item in sorted(components.items())
    )
    recovery_envelopes = _load_recovery_envelopes(recovery_calibration_paths)
    recovery_priors = _load_recovery_priors(recovery_calibration_paths)
    semantic_journal = (
        AppendOnlyOnlineSemanticEpochJournal(semantic_journal_path, run_id=run_id)
        if semantic_input_enabled
        else None
    )
    registry = None
    stop_requested = False
    serving_history: dict[str, deque[BudgetedServingSnapshot]] = {
        component: deque(maxlen=40) for component in current_budgets
    }
    decisions = []
    status_counts: Counter[str] = Counter()
    selection_pairs: Counter[str] = Counter()
    expected_preference_pairs: Counter[str] = Counter()
    expected_authorization_pairs: Counter[str] = Counter()
    incumbent_history: list[Mapping[str, Any]] = [
        {
            "tick": 0,
            "candidate_id": current_candidate_id,
            "budgets": dict(current_budgets),
            "source": "INITIAL_CONTRACT",
            "runtime_pool_attached": attached_pool is not None,
        }
    ]

    def stop_handler(_signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, stop_handler)
    signal.signal(signal.SIGTERM, stop_handler)

    def report(*, valid: bool | None = None) -> Mapping[str, Any]:
        report_decisions = (
            decisions
            if valid is not None
            else decisions[-_ONLINE_SNAPSHOT_DECISIONS:]
        )
        result = {
            "schema_version": "ams.online-component-quotes.v1",
            "run_id": run_id,
            "mode": mode,
            "started_at_monotonic_ns": started_ns,
            "finished_at_monotonic_ns": time.monotonic_ns(),
            "finished_at_utc": datetime.now(timezone.utc).isoformat(),
            "contract": {
                "path": str(contract_path.resolve()),
                "sha256": _sha256(contract_path.resolve()),
            },
            "candidate_ids": [item.candidate_id for item in candidates],
            "candidate_byte_accounting": candidate_byte_accounting,
            "candidate_comparison_basis": (
                "FIXED_TOTAL_GPU_MEMORY_BYTES_NOT_PAGE_COUNTS"
            ),
            "candidate_byte_accounting_is_experiment_audit_not_policy_input": True,
            "quote_domain_profile": quote_domain_profile,
            "public_component_admission_floor_bytes": dict(
                minimum_budget_by_component
            ),
            "candidate_domain_uses_public_admission_floor": bool(
                minimum_budget_by_component
            ),
            "semantic_input": "AMS" if semantic_input_enabled else "NONE_OS_ONLY",
            "program_effects": {
                "enabled": bool(program_may_call_effects),
                "source": (
                    None
                    if program_effects_path is None
                    else {
                        "path": str(program_effects_path.resolve()),
                        "sha256": _sha256(program_effects_path.resolve()),
                    }
                ),
                "compiled_effects": [
                    effect.to_mapping() for effect in program_may_call_effects
                ],
                "source_role_names_exposed_to_allocator": False,
            },
            "current_candidate_id": current_candidate_id,
            # The live sidecar is a latest-value control surface.  Keep its
            # historical transition tail bounded; the terminal report still
            # carries the complete incumbent history for paper auditability.
            "incumbent_history": (
                incumbent_history
                if valid is not None
                else incumbent_history[-_ONLINE_SNAPSHOT_DECISIONS:]
            ),
            "runtime_pool_follow_enabled": runtime_pool_journal_path is not None,
            "component_quote_boundary": "CLOSED_OPAQUE_QUOTES_ONLY",
            "semantic_retention_actuation": {
                "enabled": semantic_retention_plan_dir is not None,
                "opportunistic_may_retention_enabled": (
                    semantic_retention_plan_dir is not None
                ),
                "private_plan_directory": (
                    None
                    if semantic_retention_plan_dir is None
                    else str(semantic_retention_plan_dir.resolve())
                ),
                "submitted_generation_bound_tokens": (
                    submitted_generation_bound_tokens
                ),
                "raw_scope_ids_exposed": False,
            },
            "runtime_profile": {
                "offline_workload_profile_used": False,
                "future_trace_suffix_used": False,
                "physical_rate_bounds": [
                    physical_rate_lower,
                    physical_rate_upper,
                ],
                "service_horizon_seconds": service_horizon_s,
                "transition_model": (
                    "QUALIFIED_COMPONENT_OPAQUE_ONE_SIDED_INTERVAL"
                    if transition_table is not None
                    else "UNPROFILED_COMMON_INTERVAL"
                ),
                "transition_interval_seconds": [
                    0.0,
                    (
                        max(item.upper_seconds for item in transition_table.entries)
                        if transition_table is not None
                        else transition_upper_s
                    ),
                ],
                "transition_point_latency_claimed": False,
                "transition_maximum_calibrated_movement_units": (
                    transition_table.maximum_calibrated_movement_units
                    if transition_table is not None
                    else None
                ),
            },
            "status_counts": dict(status_counts),
            "selection_pair_counts": dict(selection_pairs),
            "expected_preference_pair_counts": dict(expected_preference_pairs),
            "expected_authorization_pair_counts": dict(expected_authorization_pairs),
            "decision_count": len(decisions),
            "quote_ready_count": sum(
                item.get("status") == "QUOTE_SHADOW_READY" for item in report_decisions
            ),
            "selection_disagreement_count": sum(
                bool((item.get("shadow") or {}).get("selection_disagreement"))
                for item in report_decisions
            ),
            "expected_recovery_delta_count": sum(
                bool(
                    (item.get("recovery_risk_shadow") or {}).get(
                        "has_nonzero_mean_delta"
                    )
                )
                for item in report_decisions
            ),
            "decisions": report_decisions,
            "decisions_snapshot_truncated": (
                valid is None and len(decisions) > _ONLINE_SNAPSHOT_DECISIONS
            ),
            "raw_scope_ids_exposed": False,
            "native_token_groups_exposed": False,
            "memory_actuation": (
                None
                if len(incumbent_history) == 1
                else {
                    "kind": "EXTERNAL_RUNTIME_POOL_TRANSITION_OBSERVED",
                    "sidecar_wrote_budget": False,
                    "transition_count": len(incumbent_history) - 1,
                }
            ),
            "side_effects": (
                "SERVING_TELEMETRY_AND_PRIVATE_CMM_RETENTION_PLAN"
                if semantic_retention_plan_dir is not None
                else "SERVING_TELEMETRY_ENABLE_ONLY"
            ),
            "thunderagent_enabled": False,
            "heterogeneous_components_started": False,
        }
        if valid is not None:
            result["valid"] = valid
        atomic_write_json(output, result)
        return result

    try:
        registry = _connect_registry(
            contract,
            components,
            deadline=deadline,
            retry_s=min(0.25, control_interval_s),
            serving_sample_interval_ms=serving_sample_interval_ms,
            runtime_pool=(
                None if attached_pool is None else attached_pool.to_mapping()
            ),
        )
        handles = {str(handle.name): handle for handle in registry.list_components()}
        if set(handles) != set(current_budgets):
            raise OnlineQuoteControllerError("registry component domain drifted")

        tick = 0
        _cached_adaptive_budgets: Mapping[str, int] | None = None
        _cached_adaptive_pool_gen: int | None = None
        _cached_adaptive_candidates: tuple[Any, ...] | None = None
        _cached_adaptive_candidate_budgets: dict[str, dict[str, int]] | None = None
        while time.monotonic() < deadline and not stop_requested:
            tick += 1
            tick_started = time.monotonic_ns()
            row: dict[str, Any] = {
                "tick": tick,
                "captured_at_monotonic_ns": tick_started,
                "captured_at_unix_seconds": time.time(),
                "status": "NOT_EVALUATED",
                "actuation": None,
            }
            try:
                if (
                    runtime_pool_journal_path is not None
                    and runtime_pool_journal_path.is_file()
                ):
                    # A resize transaction briefly publishes PREPARED while
                    # both CMMs converge.  Treat that as a causal wait, not
                    # as a sidecar exception; only an actual reconciliation
                    # state is safety-significant.
                    pool = read_runtime_pool(
                        runtime_pool_journal_path, require_active=False
                    )
                    pool_gate_status = _runtime_pool_gate_status(pool.status)
                    if pool_gate_status is not None:
                        row["status"] = pool_gate_status
                        row["pool_status"] = pool.status
                        continue
                    if pool.pool_budget_bytes != pool_bytes:
                        raise OnlineQuoteControllerError(
                            "runtime pool byte authority differs from contract"
                        )
                    observed_budgets = dict(pool.component_budgets or ())
                    try:
                        observed_candidate = _candidate_for_budgets(
                            candidate_budgets, observed_budgets
                        )
                    except OnlineQuoteControllerError:
                        if not adaptive_quote_domain:
                            raise
                        # A CMM reclaim envelope can yield a safe partial
                        # target between two pre-action geometric points.  It
                        # is now the real incumbent, not an error.  Name it by
                        # its public byte vector, then rebuild the adaptive
                        # domain below with this vector as its control row.
                        observed_candidate = runtime_incumbent_candidate_id(
                            observed_budgets
                        )
                    if observed_candidate != current_candidate_id:
                        current_budgets = observed_budgets
                        current_candidate_id = observed_candidate
                        incumbent_history.append(
                            {
                                "tick": tick,
                                "candidate_id": current_candidate_id,
                                "budgets": dict(current_budgets),
                                "pool_generation": pool.pool_generation,
                                "source": "RUNTIME_POOL_ACTIVE_TERMINAL",
                            }
                        )
                    if adaptive_quote_domain:
                        # Recompile the public geometric neighborhood around
                        # the committed incumbent.  The old implementation
                        # froze the candidate lattice at bootstrap; after a
                        # large semantic move, that made every reverse target
                        # fall outside the qualified movement trust region.
                        # Recompilation uses only public byte budgets, local
                        # allocation units and the admission floor.  CMM
                        # residency remains private and is queried below via
                        # the normal opaque preview interface.
                        _adaptive_cache_hit = (
                            _cached_adaptive_budgets is not None
                            and observed_budgets == _cached_adaptive_budgets
                            and pool.pool_generation == _cached_adaptive_pool_gen
                            and _cached_adaptive_candidates is not None
                        )
                        if _adaptive_cache_hit:
                            candidates = _cached_adaptive_candidates
                            candidate_budgets = _cached_adaptive_candidate_budgets
                        else:
                            refreshed = experiment_candidates(
                                contract,
                                components,
                                candidate_domain="geometric",
                                runtime_pool=pool.to_mapping(),
                                minimum_budget_bytes_by_component=(
                                    minimum_budget_by_component
                                ),
                            )
                            refreshed = representative_candidates(
                                refreshed,
                                parent_component_id=str(
                                    components["parent"]["component_id"]
                                ),
                                profile="bounded_geometric",
                            )
                            relabeled = []
                            used_candidate_ids: set[str] = set()
                            # Process the control vector first.  Candidate ids are
                            # otherwise sorted lexicographically, so a directed
                            # target named like the incumbent could claim the
                            # incumbent label before the control row is visited.
                            for item in sorted(
                                refreshed,
                                key=lambda row: row.candidate_id != "control",
                            ):
                                candidate_id = (
                                    current_candidate_id
                                    if item.candidate_id == "control"
                                    else item.candidate_id
                                )
                                # The incumbent label can itself be a directed
                                # label (for example ``childward``).  A fresh
                                # local lattice may contain a same-direction
                                # target with that bootstrap label, which would
                                # make the public candidate map non-unique. Keep
                                # the incumbent label stable for the receding
                                # controller and give the colliding target a
                                # deterministic step suffix.
                                if candidate_id in used_candidate_ids:
                                    if item.candidate_id == "control":
                                        # The control row was inserted above in
                                        # the generated order and is the only
                                        # legitimate use of the incumbent label.
                                        continue
                                    candidate_id = f"{candidate_id}_step"
                                    suffix = 2
                                    while candidate_id in used_candidate_ids:
                                        candidate_id = (
                                            f"{item.candidate_id}_step{suffix}"
                                        )
                                        suffix += 1
                                used_candidate_ids.add(candidate_id)
                                relabeled.append(
                                    RuntimeBudgetVector.create(
                                        candidate_id, item.by_component
                                    )
                                )
                            candidates = tuple(relabeled)
                            candidate_budgets = {
                                item.candidate_id: {
                                    str(component): int(budget)
                                    for component, budget in item.by_component.items()
                                }
                                for item in candidates
                            }
                            _cached_adaptive_budgets = dict(observed_budgets)
                            _cached_adaptive_pool_gen = pool.pool_generation
                            _cached_adaptive_candidates = candidates
                            _cached_adaptive_candidate_budgets = candidate_budgets
                row["current_candidate_id"] = current_candidate_id
                if semantic_input_enabled:
                    assert semantic_journal is not None
                    epoch = semantic_journal.latest()
                    if epoch is None:
                        row["status"] = "WAITING_FOR_SEMANTIC_EPOCH"
                        continue
                    materialized = _materialized_epoch(epoch, tick=tick)
                    semantic_generation = epoch.semantic_generation
                    semantic_sequence = epoch.sequence
                    semantic_entry_digest = epoch.entry_digest
                    generation_reader = lambda: read_semantic_generation(
                        generation_beacon_path
                    )
                else:
                    epoch, materialized = _materialized_os_cut(
                        run_id=run_id, tick=tick
                    )
                    semantic_generation = 0
                    semantic_sequence = tick
                    semantic_entry_digest = str(epoch["entry_digest"])
                    generation_reader = lambda: 0
                observed_holder: dict[str, Mapping[str, Any]] = {}

                def read_epoch() -> Any:
                    if semantic_input_enabled:
                        assert semantic_journal is not None
                        return semantic_journal.latest()
                    return epoch

                def sample_cmm(
                    cut: Mapping[str, Any],
                    target_endpoints: Sequence[OnlineCMMEndpoint],
                ) -> Mapping[str, Any]:
                    observed = capture_online_cmm_state(
                        cut,
                        target_endpoints,
                        timeout_s=30.0,
                        poll_interval_s=0.001,
                        maximum_cross_component_skew_ms=50.0,
                    )
                    observed_holder["value"] = observed
                    return observed

                capture = capture_kvcached_candidate_preview_lattice(
                    materialized=materialized,
                    candidate_budgets=candidate_budgets,
                    current_budgets=current_budgets,
                    base_endpoints=endpoints,
                    read_semantic_epoch=read_epoch,
                    read_semantic_generation=generation_reader,
                    sample_cmm_state=sample_cmm,
                    advisory_policy_cut=True,
                )
                row["preview_capture"] = _capture_public_without_private(capture)
                if not capture.coherent:
                    row["status"] = capture.status
                    continue
                observed = observed_holder["value"]
                current_serving = {
                    component: handles[component].connector.get_serving_info()
                    for component in sorted(handles)
                }
                if not all(item.is_active for item in current_serving.values()):
                    row["status"] = "SERVING_INFO_NOT_ACTIVE"
                    continue
                if semantic_input_enabled:
                    assert semantic_journal is not None
                    latest_epoch = semantic_journal.latest()
                    latest_generation = read_semantic_generation(
                        generation_beacon_path
                    )
                    if (
                        latest_epoch is None
                        or latest_epoch.entry_digest != semantic_entry_digest
                        or latest_generation != semantic_generation
                    ):
                        row["status"] = "SEMANTIC_EPOCH_DRIFT_AFTER_SERVING_READ"
                        continue
                quote_cut_ns = time.monotonic_ns()
                for component, serving in current_serving.items():
                    history = serving_history[component]
                    if (
                        not history
                        or serving.last_update_ts_us
                        > history[-1].serving.last_update_ts_us
                    ):
                        history.append(
                            BudgetedServingSnapshot(
                                budget_bytes=current_budgets[component],
                                serving=serving,
                            )
                        )

                states = _component_states(capture, observed)
                if semantic_input_enabled:
                    bindings = epoch.resource_scope_bindings
                    weights = _root_weights(bindings)
                    if not weights:
                        row["status"] = "NO_LIVE_ROOT_FRONTIER"
                        continue
                    frontier = compile_runtime_frontier(
                        bindings,
                        states,
                        root_weights=weights,
                        current_events=epoch.proxy_active_requests,
                    )
                    intents = compile_frontier_residency_intents(
                        frontier,
                        bindings,
                        semantic_epoch=semantic_generation,
                    )
                    candidate_semantic_debt, candidate_semantic_debt_audit = (
                        _candidate_semantic_recovery_debt(
                            candidates=candidates,
                            current_budgets=current_budgets,
                            states=states,
                            bindings=bindings,
                            intents=intents,
                            recovery_priors=recovery_priors,
                            submitted_generation_bound_tokens=(
                                submitted_generation_bound_tokens
                            ),
                            service_horizon_seconds=service_horizon_s,
                        )
                    )
                    continuation_alternatives = compile_exact_return_alternatives(
                        frontier
                    )
                    may_call_alternatives = compile_may_call_alternatives(
                        frontier,
                        program_may_call_effects,
                        component_domain=tuple(current_budgets),
                    )
                else:
                    bindings = {}
                    frontier = None
                    intents = ()
                    candidate_semantic_debt = {
                        (candidate.candidate_id, component): PrivateInterval(0.0, 0.0)
                        for candidate in candidates
                        for component in candidate.by_component
                    }
                    candidate_semantic_debt_audit = {
                        "status": "DISABLED_NO_AMS",
                        "component_native_state_used": False,
                    }
                    continuation_alternatives = ()
                    may_call_alternatives = ()
                row["candidate_semantic_debt"] = candidate_semantic_debt_audit
                if semantic_retention_plan_dir is not None:
                    row["semantic_retention_plan"] = (
                        _publish_private_retention_plans(
                            plan_dir=semantic_retention_plan_dir,
                            current_budgets=current_budgets,
                            states=states,
                            bindings=bindings,
                            intents=intents,
                            recovery_priors=recovery_priors,
                            semantic_epoch=semantic_generation,
                            submitted_generation_bound_tokens=(
                                submitted_generation_bound_tokens
                            ),
                        )
                    )

                rates = {}
                rate_estimates = {}
                rate_audit = {}
                latest_rate_observation = {}
                for component in sorted(current_budgets):
                    windows = budgeted_completed_work_windows(
                        tuple(serving_history[component])
                    )
                    estimate = estimate_causal_service_rate(
                        [
                            item.window
                            for item in windows
                            if item.budget_bytes == current_budgets[component]
                        ],
                        cut_monotonic_ns=quote_cut_ns,
                        physical_rate_lower=physical_rate_lower,
                        physical_rate_upper=physical_rate_upper,
                    )
                    rate_estimates[component] = estimate
                    support = (
                        ObservedBudgetRate(
                            budget_bytes=current_budgets[component],
                            estimate=estimate,
                        ),
                    )
                    for target in sorted(
                        {row[component] for row in candidate_budgets.values()}
                    ):
                        envelope = interpolate_causal_budget_rate(
                            support,
                            target_budget_bytes=target,
                            cut_monotonic_ns=quote_cut_ns,
                            physical_rate_lower=physical_rate_lower,
                            physical_rate_upper=physical_rate_upper,
                        )
                        rates[(component, target)] = envelope
                    rate_audit[component] = {
                        "estimate_status": estimate.status,
                        "sample_count": estimate.sample_count,
                        "current_budget_bytes": current_budgets[component],
                        "current_rate_interval": estimate.rate.to_private_mapping(),
                        "target_envelopes": {
                            str(target): {
                                "status": rates[(component, target)].status,
                                "rate_interval": rates[
                                    (component, target)
                                ].rate.to_private_mapping(),
                            }
                            for target in sorted(
                                {
                                    vector[component]
                                    for vector in candidate_budgets.values()
                                }
                            )
                        },
                    }
                    latest_rate_observation[component] = (
                        estimate.latest_observation_finished_monotonic_ns
                    )

                raw_by_candidate_component = {
                    (item.candidate_id, item.component_instance_id): item
                    for item in capture.private_previews
                }
                policy_available_statuses = {
                    "NOOP",
                    "EXACT_EVICTABLE_ONLY",
                    "ADMISSION_SAFE_BOUND",
                }
                available_candidate_ids = {
                    candidate.candidate_id
                    for candidate in candidates
                    if all(
                        str(
                            raw_by_candidate_component[
                                (candidate.candidate_id, component)
                            ].raw_preview.get("status")
                            or ""
                        )
                        in policy_available_statuses
                        for component in candidate_budgets[candidate.candidate_id]
                    )
                }
                transition_support_candidate_ids = set(available_candidate_ids)
                if transition_table is not None:
                    transition_support_candidate_ids = {
                        candidate.candidate_id
                        for candidate in candidates
                        if candidate.candidate_id in available_candidate_ids
                        and all(
                            transition_table.target_is_within_calibrated_support(
                                component,
                                source_budget_bytes=current_budgets[component],
                                target_budget_bytes=target,
                            )
                            for component, target in candidate_budgets[
                                candidate.candidate_id
                            ].items()
                        )
                    }
                    available_candidate_ids &= transition_support_candidate_ids
                if not _current_candidate_is_quotable(
                    current_candidate_id, available_candidate_ids
                ):
                    row["status"] = "CURRENT_CANDIDATE_PREVIEW_UNAVAILABLE"
                    continue
                row["candidate_availability"] = {
                    "available_candidate_ids": sorted(available_candidate_ids),
                    "unavailable_candidate_ids": sorted(
                        set(candidate_budgets) - available_candidate_ids
                    ),
                    "transition_support_filtered_candidate_count": len(
                        set(candidate_budgets) - transition_support_candidate_ids
                    ),
                    "unavailable_targets_visible_to_allocator": False,
                }
                private_candidates = []
                service_certificates = {}
                service_certificates_by_target = {}
                successor_component_certificates = {}
                successor_certificates_by_target = {}
                transition_certificates = {}
                for candidate in candidates:
                    if candidate.candidate_id not in available_candidate_ids:
                        continue
                    component_previews = []
                    for component, target in sorted(
                        candidate_budgets[candidate.candidate_id].items()
                    ):
                        raw = raw_by_candidate_component[
                            (candidate.candidate_id, component)
                        ]
                        if transition_table is None:
                            transition = (
                                PrivateInterval(0.0, 0.0)
                                if target == current_budgets[component]
                                else PrivateInterval(0.0, transition_upper_s)
                            )
                        else:
                            transition_certificate = transition_table.quote(
                                component,
                                source_budget_bytes=current_budgets[component],
                                target_budget_bytes=target,
                            )
                            transition = transition_certificate.interval
                            transition_certificates.setdefault(
                                candidate.candidate_id, {}
                            )[component] = transition_certificate.to_public_mapping()
                        component_previews.append(
                            build_kvcached_private_preview(
                                component_instance_id=component,
                                source_budget_bytes=current_budgets[component],
                                raw_recovery_preview=raw.raw_preview,
                                service_work=anonymous_service_work(
                                    current_serving[component]
                                ),
                                service_rate=rates[(component, target)].rate,
                                service_horizon_seconds=service_horizon_s,
                                transition_seconds=transition,
                                recovery_envelopes=recovery_envelopes,
                                recovery_cost_priors=recovery_priors,
                                anonymous_reuse_evidence=(),
                                confidence=rates[(component, target)].confidence,
                                semantic_epoch=semantic_generation,
                                cut_monotonic_ns=quote_cut_ns,
                                latest_service_observation_finished_monotonic_ns=(
                                    latest_rate_observation[component]
                                ),
                                semantic_recovery_debt=(
                                    candidate_semantic_debt[
                                        (candidate.candidate_id, component)
                                    ]
                                ),
                            )
                        )
                        rate_estimate = rate_estimates[component]
                        visible_work = anonymous_service_work(
                            current_serving[component]
                        )
                        # OS and Full consume the same component-private
                        # current-service certificate.  PL changes global
                        # composition, not this lowering; computing it twice
                        # doubled sidecar work for every candidate/component.
                        service_key = (component, int(target))
                        service_certificate = service_certificates_by_target.get(
                            service_key
                        )
                        if service_certificate is None:
                            service_certificate = lower_kvcached_expected_service_cost(
                                component_instance_id=component,
                                component_state_stamp=states[component],
                                source_budget_bytes=current_budgets[component],
                                target_budget_bytes=target,
                                outstanding_work=visible_work,
                                expected_current_service_rate=(
                                    rate_estimate.expected_rate
                                ),
                                current_service_rate_uncertainty=(
                                    rate_estimate.prediction_uncertainty_rate
                                ),
                                service_horizon_seconds=service_horizon_s,
                                semantic_epoch=semantic_generation,
                                cut_monotonic_ns=quote_cut_ns,
                                latest_observation_finished_monotonic_ns=(
                                    latest_rate_observation[component]
                                ),
                                serialized_successor_work=PrivateInterval(0.0, 0.0),
                            )
                            service_certificates_by_target[service_key] = (
                                service_certificate
                            )
                        for service_arm in (OURS_OS, OURS_FULL):
                            service_certificates[
                                (
                                    service_arm,
                                    candidate.candidate_id,
                                    component,
                                )
                            ] = service_certificate
                    reserve = pool_bytes - sum(
                        item.target_budget_bytes for item in component_previews
                    )
                    private_candidates.append(
                        PrivateGlobalBudgetPreview(
                            candidate_id=candidate.candidate_id,
                            pool_budget_bytes=pool_bytes,
                            reserve_bytes=reserve,
                            component_previews=tuple(component_previews),
                        )
                    )
                # Policy comparison uses the cheap component-advertised
                # service floor. Immediate actions remain restricted by a new
                # exact donor preview captured by the receding controller.
                # Successor service runs after the current stage
                # completes, so its recourse domain is the complete frozen
                # byte lattice, not today's transient locked-state subset.
                for alternative in continuation_alternatives:
                    for future_candidate in candidates:
                        for component, target in sorted(
                            candidate_budgets[future_candidate.candidate_id].items()
                        ):
                            rate_estimate = rate_estimates[component]
                            work = alternative.work_for(component)
                            materialized_extent = (
                                alternative.private_materialized_extent_for(component)
                            )
                            successor_key = (
                                alternative.alternative_id,
                                component,
                                int(target),
                            )
                            successor = successor_certificates_by_target.get(
                                successor_key
                            )
                            if successor is None:
                                successor = lower_kvcached_expected_service_cost(
                                    component_instance_id=component,
                                    component_state_stamp=states[component],
                                    source_budget_bytes=current_budgets[component],
                                    target_budget_bytes=target,
                                    outstanding_work=PrivateInterval(0.0, 0.0),
                                    expected_current_service_rate=(
                                        rate_estimate.expected_rate
                                    ),
                                    current_service_rate_uncertainty=(
                                        rate_estimate.prediction_uncertainty_rate
                                    ),
                                    service_horizon_seconds=service_horizon_s,
                                    semantic_epoch=semantic_generation,
                                    cut_monotonic_ns=quote_cut_ns,
                                    latest_observation_finished_monotonic_ns=(
                                        latest_rate_observation[component]
                                    ),
                                    serialized_successor_work=PrivateInterval(
                                        work, work
                                    ),
                                    post_stage_successor_reservation_tokens=(
                                        PrivateInterval(
                                            materialized_extent,
                                            materialized_extent,
                                        )
                                    ),
                                )
                                successor_certificates_by_target[
                                    successor_key
                                ] = successor
                            successor_component_certificates[
                                (
                                    alternative.alternative_id,
                                    future_candidate.candidate_id,
                                    component,
                                )
                            ] = successor
                recourse_successor_quotes = []
                for alternative in continuation_alternatives:
                    for future_candidate in candidates:
                        certificates = [
                            successor_component_certificates[
                                (
                                    alternative.alternative_id,
                                    future_candidate.candidate_id,
                                    component,
                                )
                            ].quote
                            for component in sorted(current_budgets)
                        ]
                        if not all(item.available for item in certificates):
                            continue
                        recourse_successor_quotes.append(
                            OpaqueSuccessorServiceQuote(
                                alternative_id=alternative.alternative_id,
                                candidate_id=future_candidate.candidate_id,
                                mean_seconds=sum(
                                    float(item.mean_seconds) for item in certificates
                                ),
                                comparison_uncertainty_seconds=math.sqrt(
                                    sum(
                                        float(item.comparison_uncertainty_seconds) ** 2
                                        for item in certificates
                                    )
                                ),
                            )
                        )
                if len(recourse_successor_quotes) != (
                    len(continuation_alternatives) * len(candidates)
                ):
                    # A partially warm successor surface must not turn one
                    # alternative into an accidental deterministic branch.
                    recourse_successor_quotes = []
                recourse_transition_quotes = []
                semantic_option_surface = build_semantic_option_surface(
                    may_call_alternatives,
                    candidate_budget_bytes=candidate_budgets,
                    admitted_candidate_ids=tuple(available_candidate_ids),
                    current_candidate_id=current_candidate_id,
                    candidate_reserve_bytes={
                        str(candidate_id): int(
                            fixed_pool_bytes - sum(budgets.values())
                        )
                        for candidate_id, budgets in candidate_budgets.items()
                    },
                )
                # The imminent successor arrives before a live resize can
                # complete, so the budget chosen now must serve it.  Recourse
                # starts only after that request and is outside this factor.
                shadow = evaluate_budget_quotes(
                    private_candidates,
                    intents,
                    current_candidate_id=current_candidate_id,
                )
                public_shadow = shadow.to_mapping()
                recovery_risk_shadow = _recovery_risk_shadow(
                    private_candidates,
                    intents,
                    strict_shadow=shadow,
                )
                expected_cost_shadow = evaluate_closed_component_quote_domain(
                    private_candidates,
                    intents,
                    service_certificates=service_certificates,
                    transition_hysteresis_seconds=transition_upper_s,
                    qualified_transition_upper_charged=(transition_table is not None),
                    current_candidate_id=current_candidate_id,
                    recourse_successor_quotes=tuple(recourse_successor_quotes),
                    recourse_transition_quotes=tuple(recourse_transition_quotes),
                    semantic_option_surface=semantic_option_surface,
                )
                row.update(
                    {
                        "status": "QUOTE_SHADOW_READY",
                        "semantic_epoch": {
                            "sequence": semantic_sequence,
                            "generation": semantic_generation,
                            "entry_digest": semantic_entry_digest,
                        },
                        "frontier": (
                            _frontier_public(frontier)
                            if frontier is not None
                            else None
                        ),
                        "intent_summary": {
                            "count": len(intents),
                            "must_blocks_frontier_count": sum(
                                item.return_class == "MUST"
                                and item.frontier_relation == "BLOCKS_FRONTIER"
                                for item in intents
                            ),
                            "may_off_frontier_count": sum(
                                item.return_class == "MAY"
                                and item.frontier_relation == "OFF_FRONTIER"
                                for item in intents
                            ),
                            "opaque_scope_digests_persisted": False,
                            "continuation_alternative_count": len(
                                continuation_alternatives
                            ),
                            "may_call_alternative_count": len(
                                may_call_alternatives
                            ),
                            "branch_probabilities_used": False,
                        },
                        "serving_info": {
                            component: _serving_mapping(serving)
                            for component, serving in current_serving.items()
                        },
                        "rate_audit": rate_audit,
                        "shadow": public_shadow,
                        "recovery_risk_shadow": recovery_risk_shadow,
                        "expected_cost_shadow": expected_cost_shadow,
                        "transition_cost_quotes": (
                            transition_certificates
                            if transition_table is not None
                            else None
                        ),
                    }
                )
                selection_pairs[
                    f"{shadow.ours_os.selected_candidate_id}->"
                    f"{shadow.ours_full.selected_candidate_id}"
                ] += 1
                if expected_cost_shadow["available"]:
                    expected_preference_pairs[
                        f"{expected_cost_shadow['ours_os']['preferred_candidate_id']}->"
                        f"{expected_cost_shadow['ours_full']['preferred_candidate_id']}"
                    ] += 1
                    expected_authorization_pairs[
                        f"{expected_cost_shadow['ours_os']['authorized_candidate_id']}->"
                        f"{expected_cost_shadow['ours_full']['authorized_candidate_id']}"
                    ] += 1
            except Exception as exc:  # noqa: BLE001
                if _semantic_lease_race(exc):
                    row["status"] = "SEMANTIC_LEASE_RACE"
                    row["retryable"] = True
                else:
                    row["status"] = "TICK_ERROR"
                row["error"] = f"{type(exc).__name__}: {exc}"
            finally:
                row["finished_at_monotonic_ns"] = time.monotonic_ns()
                decisions.append(row)
                status_counts[str(row["status"])] += 1
                report()
                remaining = control_interval_s - (
                    (time.monotonic_ns() - tick_started) / 1e9
                )
                if remaining > 0.0:
                    time.sleep(remaining)
        valid = any(item.get("status") == "QUOTE_SHADOW_READY" for item in decisions)
        return report(valid=valid)
    except Exception as exc:  # noqa: BLE001
        status_counts["CONTROLLER_ERROR"] += 1
        decisions.append(
            {
                "tick": len(decisions) + 1,
                "status": "CONTROLLER_ERROR",
                "error": f"{type(exc).__name__}: {exc}",
                "actuation": None,
            }
        )
        return report(valid=False)
    finally:
        if registry is not None:
            for handle in list(registry.list_components()):
                try:
                    registry.unregister(handle.name, force=True)
                except Exception:
                    pass


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--contract", type=Path, required=True)
    parser.add_argument("--mode", required=True)
    parser.add_argument("--run-id", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--semantic-journal", type=Path, required=True)
    parser.add_argument("--generation-beacon", type=Path, required=True)
    parser.add_argument(
        "--recovery-calibration", type=Path, action="append", default=[]
    )
    parser.add_argument("--timeout-s", type=float, default=7200.0)
    parser.add_argument("--control-interval-s", type=float, default=2.0)
    parser.add_argument("--serving-sample-interval-ms", type=int, default=20)
    parser.add_argument("--service-horizon-s", type=float, default=30.0)
    parser.add_argument("--transition-upper-s", type=float, default=2.0)
    parser.add_argument("--physical-rate-lower", type=float, default=1e-4)
    parser.add_argument("--physical-rate-upper", type=float, default=1024.0)
    parser.add_argument("--runtime-pool-journal", type=Path)
    parser.add_argument(
        "--minimum-component-budget-gib",
        type=float,
        default=None,
        help="public CMM admission floor used to compile floor-adjacent candidates",
    )
    parser.add_argument(
        "--quote-domain-profile",
        choices=(
            "representative",
            "wide",
            "fixed_q8_q16",
            "bounded_geometric",
            "r76b_runtime",
            "local_geometric_q16",
            "local_geometric_q32",
            "local_geometric_q64",
            "local_geometric_q128",
            "adaptive_bounded_geometric",
        ),
        default="representative",
    )
    parser.add_argument("--semantic-retention-plan-dir", type=Path)
    parser.add_argument("--program-effects", type=Path)
    parser.add_argument(
        "--os-only",
        action="store_true",
        help="capture physical/serving state without reading AMS semantics",
    )
    parser.add_argument(
        "--submitted-generation-bound-tokens", type=int, default=16384
    )
    args = parser.parse_args()
    result = control(
        contract_path=args.contract.resolve(),
        mode=args.mode,
        run_id=args.run_id,
        output=args.output.resolve(),
        semantic_journal_path=args.semantic_journal.resolve(),
        generation_beacon_path=args.generation_beacon.resolve(),
        recovery_calibration_paths=tuple(
            path.resolve() for path in args.recovery_calibration
        ),
        timeout_s=args.timeout_s,
        control_interval_s=args.control_interval_s,
        serving_sample_interval_ms=args.serving_sample_interval_ms,
        service_horizon_s=args.service_horizon_s,
        transition_upper_s=args.transition_upper_s,
        physical_rate_lower=args.physical_rate_lower,
        physical_rate_upper=args.physical_rate_upper,
        runtime_pool_journal_path=(
            None
            if args.runtime_pool_journal is None
            else args.runtime_pool_journal.resolve()
        ),
        quote_domain_profile=args.quote_domain_profile,
        minimum_component_budget_bytes=(
            None
            if args.minimum_component_budget_gib is None
            else int(args.minimum_component_budget_gib * (2**30))
        ),
        semantic_retention_plan_dir=(
            None
            if args.semantic_retention_plan_dir is None
            else args.semantic_retention_plan_dir.resolve()
        ),
        submitted_generation_bound_tokens=(
            args.submitted_generation_bound_tokens
        ),
        program_effects_path=(
            None
            if args.program_effects is None
            else args.program_effects.resolve()
        ),
        semantic_input_enabled=not args.os_only,
    )
    print(json.dumps({"output": str(args.output), "valid": result["valid"]}))
    return 0 if result["valid"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
