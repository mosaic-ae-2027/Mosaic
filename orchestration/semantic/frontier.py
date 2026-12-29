"""Compile a materialized concurrent cut into AME progress/residency pressure.

The compiler consumes only events and CMM request state visible at the cut.  A
root's progress weight is divided across its currently active continuations;
its residency weight is divided separately across live but suspended
continuations.  Consequently neither request concurrency nor subagent fan-out
can multiply the root-level objective.

Raw identities remain in a private scope-value join used by the shrink-preview
compiler.  ``to_mapping()`` exposes only de-identified aggregates and digests.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, replace
from typing import Any, Mapping, Sequence, Tuple

from orchestration.semantic.pressure import SemanticPressure


class RuntimeFrontierError(ValueError):
    """Raised when a runtime cut cannot form a sound root-conserving frontier."""


def _canonical(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise RuntimeFrontierError("frontier input must be finite JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise RuntimeFrontierError(f"{name} must be a nonempty string")
    return value


def _weight(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise RuntimeFrontierError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result <= 0.0:
        raise RuntimeFrontierError(f"{name} must be finite and positive")
    return result


def _physical_state(value: Mapping[str, Any]) -> Mapping[str, Any]:
    current = value
    if isinstance(current.get("state_stamp"), Mapping):
        current = current["state_stamp"]
    if isinstance(current.get("physical_state"), Mapping):
        current = current["physical_state"]
    if not isinstance(current, Mapping):
        raise RuntimeFrontierError("component state must contain a physical state")
    return current


@dataclass(frozen=True)
class RuntimeFrontierCompilation:
    pressure: SemanticPressure
    residency_mass: Tuple[Tuple[str, float], ...]
    private_scope_live_values: Tuple[Tuple[str, float], ...]
    active_root_count: int
    active_continuation_count: int
    suspended_root_count: int
    suspended_continuation_count: int
    semantic_digest: str
    identity_preimage_digest: str
    # Physical requests can race ahead of the append-only semantic snapshot
    # under concurrent agents. They remain visible to OS/CMM backlog control
    # but carry no PL attribution until a later epoch joins them to a lease.
    unmatched_physical_request_count: int = 0
    progress_model: str = "CURRENT_FRONTIER"
    progress_model_digest: str | None = None
    exact_return_successor_mass: Tuple[Tuple[str, float], ...] = ()
    exact_return_successor_count: Tuple[Tuple[str, float], ...] = ()
    exact_return_source_mass: Tuple[Tuple[str, float], ...] = ()
    exact_return_root_mass: float = 0.0
    fallback_progress_mass: Tuple[Tuple[str, float], ...] = ()
    exact_return_root_count: int = 0
    retained_token_demand: Tuple[Tuple[str, int], ...] = ()
    exact_return_retained_token_demand: Tuple[Tuple[str, int], ...] = ()
    exact_return_source_materialized_token_demand: Tuple[Tuple[str, int], ...] = ()
    private_scope_retained_tokens: Tuple[Tuple[str, int], ...] = ()
    active_token_demand: Tuple[Tuple[str, int], ...] = ()
    active_retained_token_demand: Tuple[Tuple[str, int], ...] = ()
    exact_return_retained_token_demand_by_edge: Tuple[Tuple[str, str, float], ...] = ()
    # Public, root-conserving routing relation.  It carries no continuation or
    # component-type identity and is the PL input to route-aware backpressure.
    exact_return_root_mass_by_edge: Tuple[Tuple[str, str, float], ...] = ()
    # Eventual routing remains live between a child's individual requests.
    # This aggregate is public; scope-level liveness remains CMM-private.
    must_return_root_mass_by_edge: Tuple[Tuple[str, str, float], ...] = ()
    # Roots currently executing after traversing a materialized return edge.
    # This preserves stage identity when entry and return share a component.
    realized_return_root_mass_by_edge: Tuple[Tuple[str, str, float], ...] = ()
    # Online lower bound on dynamic continuation depth.  Each active root
    # contributes its root weight times the number of requests already
    # materialized by its current continuation.  This is de-identified PL
    # lifecycle state, not a prediction and not component-private cache state.
    attained_request_mass: Tuple[Tuple[str, float], ...] = ()
    must_return_attained_request_mass_by_edge: Tuple[
        Tuple[str, str, float], ...
    ] = ()
    realized_return_attained_request_mass_by_edge: Tuple[
        Tuple[str, str, float], ...
    ] = ()
    # Private adapter-only join. Deliberately absent from ``to_mapping``.
    exact_return_scope_live_values: Tuple[Tuple[str, float], ...] = ()
    # A live child owns an eventual return edge to its suspended parent even
    # between the child's individual inference requests.  This private join is
    # intentionally separate from ``exact_return_scope_live_values``: the
    # latter describes the immediate progress frontier, whereas this field is
    # a continuation-lifecycle obligation used for residency retention.
    must_return_scope_live_values: Tuple[Tuple[str, float], ...] = ()
    # Private, online-only progress attained by the live child that owns each
    # eventual return edge. This is observed progress, not a predicted suffix.
    must_return_scope_attained_progress: Tuple[Tuple[str, int], ...] = ()

    def to_mapping(self) -> Mapping[str, Any]:
        """Return policy features; raw and opaque identity bindings are absent."""

        return {
            "schema_version": "ame.runtime-frontier-pressure.v1",
            "information_boundary": "ONLINE_MATERIALIZED_CUT_ONLY",
            "progress_conservation_unit": "ROOT",
            "progress_sharing": "EQUAL_ACTIVE_CONTINUATIONS_PER_ROOT",
            "residency_sharing": "EQUAL_SUSPENDED_CONTINUATIONS_PER_ROOT",
            "progress_mass": dict(self.pressure.progress_mass),
            "attained_request_mass": dict(self.attained_request_mass),
            "attained_request_mass_unit": (
                "ROOT_WEIGHT_TIMES_MATERIALIZED_REQUEST_ORDINAL"
            ),
            "active_root_mass": self.pressure.active_root_mass,
            "residency_mass": dict(self.residency_mass),
            "active_root_count": self.active_root_count,
            "active_continuation_count": self.active_continuation_count,
            "suspended_root_count": self.suspended_root_count,
            "suspended_continuation_count": self.suspended_continuation_count,
            "unmatched_physical_request_count": (
                self.unmatched_physical_request_count
            ),
            "progress_model": self.progress_model,
            "progress_model_digest": self.progress_model_digest,
            "exact_return_successor_mass": dict(self.exact_return_successor_mass),
            "exact_return_successor_count": dict(self.exact_return_successor_count),
            "exact_return_source_mass": dict(self.exact_return_source_mass),
            "exact_return_root_mass": self.exact_return_root_mass,
            "fallback_progress_mass": dict(self.fallback_progress_mass),
            "exact_return_root_count": self.exact_return_root_count,
            "retained_token_demand": dict(self.retained_token_demand),
            "exact_return_retained_token_demand": dict(
                self.exact_return_retained_token_demand
            ),
            "retained_footprint_unit": "TOKENS",
            "active_token_demand": dict(self.active_token_demand),
            "active_retained_token_demand": dict(self.active_retained_token_demand),
            "exact_return_retained_token_demand_by_edge": [
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "retained_tokens": tokens,
                }
                for source, target, tokens in (
                    self.exact_return_retained_token_demand_by_edge
                )
            ],
            "exact_return_root_mass_by_edge": [
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "root_mass": mass,
                }
                for source, target, mass in self.exact_return_root_mass_by_edge
            ],
            "must_return_root_mass_by_edge": [
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "root_mass": mass,
                }
                for source, target, mass in self.must_return_root_mass_by_edge
            ],
            "realized_return_root_mass_by_edge": [
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "root_mass": mass,
                }
                for source, target, mass in (
                    self.realized_return_root_mass_by_edge
                )
            ],
            "must_return_attained_request_mass_by_edge": [
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "attained_request_mass": mass,
                }
                for source, target, mass in (
                    self.must_return_attained_request_mass_by_edge
                )
            ],
            "realized_return_attained_request_mass_by_edge": [
                {
                    "source_component_id": source,
                    "target_component_id": target,
                    "attained_request_mass": mass,
                }
                for source, target, mass in (
                    self.realized_return_attained_request_mass_by_edge
                )
            ],
        }


def apply_progress_transition_horizon(
    frontier: RuntimeFrontierCompilation,
    transition_matrix: Mapping[str, Mapping[str, float]],
    *,
    model_digest: str,
) -> RuntimeFrontierCompilation:
    """Price the current and one reachable successor stage as remaining work.

    A live child-to-suspended-parent return edge is an exact successor and
    therefore overrides the statistical profile for that root.  The profile
    is used only for active roots without such a materialized return edge.
    Current and successor are two normalized critical-path work units, so the
    sum conserves root mass and cannot amplify subagent fan-out.  Residency
    liveness remains the exact current cut and is not predicted.
    """

    if not isinstance(model_digest, str) or not model_digest.strip():
        raise RuntimeFrontierError("progress transition model digest is required")
    components = set(transition_matrix)
    if not components:
        raise RuntimeFrontierError("progress transition matrix must not be empty")
    normalized: dict[str, dict[str, float]] = {}
    for source, raw_row in transition_matrix.items():
        if (
            not isinstance(source, str)
            or not source
            or not isinstance(raw_row, Mapping)
        ):
            raise RuntimeFrontierError("progress transition matrix is malformed")
        row: dict[str, float] = {}
        for target, raw_probability in raw_row.items():
            if target not in components:
                raise RuntimeFrontierError(
                    "progress transition target is outside the component domain"
                )
            try:
                probability = float(raw_probability)
            except (TypeError, ValueError) as exc:
                raise RuntimeFrontierError(
                    "progress transition probability must be numeric"
                ) from exc
            if not math.isfinite(probability) or probability < 0.0:
                raise RuntimeFrontierError(
                    "progress transition probability must be finite and nonnegative"
                )
            row[str(target)] = probability
        if set(row) != components or not math.isclose(
            sum(row.values()), 1.0, rel_tol=1e-9, abs_tol=1e-9
        ):
            raise RuntimeFrontierError(
                "every progress transition row must cover the domain and sum to one"
            )
        normalized[source] = row

    current = dict(frontier.pressure.progress_mass)
    if not set(current).issubset(components):
        raise RuntimeFrontierError(
            "current progress contains a component absent from the transition model"
        )
    exact_successor = dict(frontier.exact_return_successor_mass)
    if not set(exact_successor).issubset(components):
        raise RuntimeFrontierError(
            "exact return successor is outside the component domain"
        )
    # Backward-compatible fallback for synthetic/unit frontiers constructed
    # before exact return metadata existed.
    fallback = dict(frontier.fallback_progress_mass)
    if not fallback and not exact_successor:
        fallback = dict(current)
    if not set(fallback).issubset(components):
        raise RuntimeFrontierError("fallback progress is outside the component domain")
    successor = {
        component: float(exact_successor.get(component, 0.0))
        for component in sorted(components)
    }
    for source, mass in fallback.items():
        for target, probability in normalized[source].items():
            successor[target] += float(mass) * probability
    if not math.isclose(
        sum(successor.values()),
        frontier.pressure.active_root_mass,
        rel_tol=1e-9,
        abs_tol=1e-9,
    ):
        raise RuntimeFrontierError(
            "exact-return and fallback successor mass must conserve roots"
        )
    projected = {
        component: 0.5 * (float(current.get(component, 0.0)) + successor[component])
        for component in sorted(components)
    }
    projected_mass = tuple(
        (component, value)
        for component, value in sorted(projected.items())
        if value > 0.0
    )
    pressure = SemanticPressure(
        progress_mass=projected_mass,
        active_root_mass=frontier.pressure.active_root_mass,
    )
    semantic_body = {
        "source_semantic_digest": frontier.semantic_digest,
        "progress_model": "CURRENT_PLUS_REACHABLE_SUCCESSOR_NORMALIZED",
        "progress_model_digest": model_digest,
        "exact_return_successor_mass": tuple(sorted(exact_successor.items())),
        "fallback_progress_mass": tuple(sorted(fallback.items())),
        "progress_mass": projected_mass,
        "active_root_mass": pressure.active_root_mass,
    }
    return replace(
        frontier,
        pressure=pressure,
        semantic_digest=_digest(semantic_body),
        progress_model=("CURRENT_PLUS_EXACT_RETURN_OR_PROFILED_SUCCESSOR_NORMALIZED"),
        progress_model_digest=model_digest,
    )


@dataclass(frozen=True)
class _Lease:
    root_id: str
    continuation_id: str
    component_id: str
    resource_scope_id: str
    parent_continuation_id: str | None
    last_completed_context_tokens: int = 0
    materialized_request_count: int = 0
    returned_from_component_ids: Tuple[str, ...] = ()


def compile_runtime_frontier(
    resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]],
    component_states: Mapping[str, Mapping[str, Any]],
    *,
    root_weights: Mapping[str, float],
    current_event: Mapping[str, Any] | None = None,
    current_events: Sequence[Mapping[str, Any]] | None = None,
) -> RuntimeFrontierCompilation:
    """Compile the active progress frontier and suspended residency leases.

    ``current_event`` is the legacy synchronous-capture interface for one
    request materialized at the proxy but not necessarily visible in the CMM
    scheduler snapshot yet.  ``current_events`` is its online counterpart: the
    process-global set of proxy-visible in-flight continuations.  Either input
    is deduplicated against scheduler-visible requests before root mass is
    assigned.  Supplying both is an error rather than silently double-counting
    a continuation.
    """

    weights = {
        _text("root_id", root_id): _weight("root_weight", value)
        for root_id, value in root_weights.items()
    }
    if not weights:
        raise RuntimeFrontierError("root_weights must not be empty")

    leases = []
    lease_by_key = {}
    lease_by_scope = {}
    for component_id, rows in sorted(resource_scope_bindings.items()):
        component = _text("component_id", component_id)
        if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
            raise RuntimeFrontierError("component bindings must be a sequence")
        for row in rows:
            root_id = _text("binding root_id", row.get("root_id"))
            continuation_id = _text(
                "binding continuation_id",
                row.get("application_continuation_id"),
            )
            scope = _text("binding backend_session_id", row.get("backend_session_id"))
            if root_id not in weights:
                raise RuntimeFrontierError("binding references an unweighted root")
            key = (root_id, continuation_id)
            if key in lease_by_key:
                raise RuntimeFrontierError("continuation is leased more than once")
            if scope in lease_by_scope:
                raise RuntimeFrontierError(
                    "backend resource scope is leased more than once"
                )
            raw_parent = row.get("parent_application_continuation_id")
            parent = (
                None
                if raw_parent is None
                else _text("binding parent continuation_id", raw_parent)
            )
            retained_tokens = row.get("last_completed_context_tokens", 0)
            if (
                not isinstance(retained_tokens, int)
                or isinstance(retained_tokens, bool)
                or retained_tokens < 0
            ):
                raise RuntimeFrontierError(
                    "binding retained context tokens must be a nonnegative integer"
                )
            materialized_count = row.get("materialized_request_count", 0)
            if (
                not isinstance(materialized_count, int)
                or isinstance(materialized_count, bool)
                or materialized_count < 0
            ):
                raise RuntimeFrontierError(
                    "binding materialized request count must be a nonnegative integer"
                )
            raw_returned_sources = row.get("returned_from_component_ids", ())
            if not isinstance(raw_returned_sources, (list, tuple)) or any(
                not isinstance(value, str) or not value
                for value in raw_returned_sources
            ):
                raise RuntimeFrontierError(
                    "binding realized-return sources must be component ids"
                )
            returned_sources = tuple(sorted(set(raw_returned_sources)))
            lease = _Lease(
                root_id,
                continuation_id,
                component,
                scope,
                parent,
                retained_tokens,
                materialized_count,
                returned_sources,
            )
            leases.append(lease)
            lease_by_key[key] = lease
            lease_by_scope[scope] = lease
    if {lease.root_id for lease in leases} != set(weights):
        raise RuntimeFrontierError("lease/root-weight coverage mismatch")

    active = set()
    active_tokens_by_key: dict[tuple[str, str], int] = {}
    materialized_tokens_by_key: dict[tuple[str, str], int] = {}
    raw_request_preimage = []
    unmatched_physical_request_count = 0
    for component_id, wrapped in sorted(component_states.items()):
        component = _text("component state id", component_id)
        state = _physical_state(wrapped)
        declared = state.get("component_instance_id")
        if declared is not None and str(declared) != component:
            raise RuntimeFrontierError("component state identity mismatch")
        for queue_name in ("pending_requests", "running_requests"):
            rows = state.get(queue_name) or []
            if not isinstance(rows, list):
                raise RuntimeFrontierError(f"{queue_name} must be a list")
            for row in rows:
                root_id = row.get("root_id")
                continuation_id = row.get("continuation_id")
                scope = row.get("resource_scope_id")
                if root_id and continuation_id:
                    key = (
                        _text("request root_id", root_id),
                        _text("request continuation_id", continuation_id),
                    )
                    lease = lease_by_key.get(key)
                    if scope and lease is not None and lease.resource_scope_id != scope:
                        raise RuntimeFrontierError(
                            "request context and backend resource scope disagree"
                        )
                elif scope:
                    # Older/current CMMs may expose only their session scope in
                    # queue rows.  The trusted lease table provides the exact
                    # continuation join; raw scope identity is discarded after
                    # compilation.
                    lease = lease_by_scope.get(
                        _text("request resource_scope_id", scope)
                    )
                    key = (
                        ("", "")
                        if lease is None
                        else (lease.root_id, lease.continuation_id)
                    )
                else:
                    lease = None
                    key = ("", "")
                if lease is None:
                    # The scheduler state and program journal are sampled
                    # independently. A newly visible physical request can
                    # therefore precede the epoch that attributes it. Its PL
                    # state is unknown at this cut; the independent OS/CMM
                    # backlog still remains available to global control.
                    unmatched_physical_request_count += 1
                    raw_request_preimage.append(
                        {
                            "component_id": component,
                            "queue": queue_name,
                            "request": dict(row),
                            "semantic_attribution": "UNMATCHED_AT_THIS_CUT",
                        }
                    )
                    continue
                if lease.component_id != component:
                    raise RuntimeFrontierError(
                        "policy-visible request does not match a live AME component lease"
                    )
                input_tokens = row.get("input_tokens", 0)
                if (
                    not isinstance(input_tokens, int)
                    or isinstance(input_tokens, bool)
                    or input_tokens < 0
                ):
                    raise RuntimeFrontierError(
                        "request input_tokens must be a nonnegative integer"
                    )
                active.add(key)
                materialized_tokens_by_key[key] = max(
                    materialized_tokens_by_key.get(key, 0), input_tokens
                )
                # Only running contexts consume mandatory service KV at this
                # cut. Pending requests contribute progress/backpressure but
                # must not be charged as already-resident state.
                if queue_name == "running_requests":
                    active_tokens_by_key[key] = max(
                        active_tokens_by_key.get(key, 0), input_tokens
                    )
                raw_request_preimage.append(
                    {
                        "component_id": component,
                        "queue": queue_name,
                        "request": dict(row),
                    }
                )

    if current_event is not None and current_events is not None:
        raise RuntimeFrontierError(
            "current_event and current_events are mutually exclusive"
        )
    materialized_events = (
        ()
        if current_event is None and current_events is None
        else ((current_event,) if current_events is None else tuple(current_events))
    )
    event_preimage = []
    for event in materialized_events:
        if not isinstance(event, Mapping):
            raise RuntimeFrontierError("current events must be objects")
        allowed = {"root_id", "continuation_id", "target_component_id"}
        if set(event) != allowed:
            raise RuntimeFrontierError(
                "current events must contain exactly root, continuation, and component"
            )
        event_key = (
            _text("event root_id", event["root_id"]),
            _text("event continuation_id", event["continuation_id"]),
        )
        event_component = _text(
            "event target_component_id", event["target_component_id"]
        )
        lease = lease_by_key.get(event_key)
        if lease is None or lease.component_id != event_component:
            raise RuntimeFrontierError("current event does not match a live lease")
        active.add(event_key)
        event_preimage.append(dict(event))

    active_by_root = {}
    for key in sorted(active):
        lease = lease_by_key[key]
        active_by_root.setdefault(lease.root_id, []).append(lease)
    progress_by_component = {}
    attained_request_by_component: dict[str, float] = {}
    active_tokens_by_component: dict[str, int] = {}
    for root_id, root_leases in active_by_root.items():
        share = weights[root_id] / len(root_leases)
        for lease in root_leases:
            progress_by_component[lease.component_id] = (
                progress_by_component.get(lease.component_id, 0.0) + share
            )
            attained_request_by_component[lease.component_id] = (
                attained_request_by_component.get(lease.component_id, 0.0)
                + share * max(1, lease.materialized_request_count)
            )
            active_tokens_by_component[lease.component_id] = (
                active_tokens_by_component.get(lease.component_id, 0)
                + active_tokens_by_key.get((lease.root_id, lease.continuation_id), 0)
            )

    # Preserve stage identity after a child terminal resumes its parent. The
    # lease table performs the private root/continuation join; only aggregate
    # component edges leave this compiler. Concurrent draining continuations
    # share the same root unit as ordinary progress.
    realized_return_root_by_edge: dict[tuple[str, str], float] = {}
    realized_return_attained_by_edge: dict[tuple[str, str], float] = {}
    # The predecessor may have no live lease after its terminal return.  Its
    # component remains in the physical state/quote domain, which is the
    # correct public domain for a realized edge.
    component_domain = set(resource_scope_bindings) | set(component_states)
    for root_id, root_leases in active_by_root.items():
        continuation_share = weights[root_id] / len(root_leases)
        for lease in root_leases:
            sources = set(lease.returned_from_component_ids)
            if not sources:
                continue
            if not sources.issubset(component_domain):
                raise RuntimeFrontierError(
                    "realized-return source is outside the component domain"
                )
            edge_share = continuation_share / len(sources)
            for source_component in sorted(sources):
                edge = (source_component, lease.component_id)
                realized_return_root_by_edge[edge] = (
                    realized_return_root_by_edge.get(edge, 0.0) + edge_share
                )
                realized_return_attained_by_edge[edge] = (
                    realized_return_attained_by_edge.get(edge, 0.0)
                    + edge_share * max(1, lease.materialized_request_count)
                )

    # A spawned continuation carries an exact return edge to its suspended
    # parent.  Compile that edge per root before aggregation: even when a root
    # has several parallel children, it contributes at most one root unit to
    # the successor frontier.  Roots without a materialized return edge retain
    # their current component shares for the statistical transition fallback.
    exact_return_by_component = {}
    exact_return_count_by_component = {}
    exact_return_source_by_component = {}
    exact_return_source_tokens_by_component: dict[str, int] = {}
    exact_return_root_mass = 0.0
    exact_return_parent_keys = set()
    exact_return_sources_by_parent: dict[tuple[str, str], set[str]] = {}
    fallback_progress_by_component = {}
    exact_return_root_count = 0
    exact_return_root_by_edge: dict[tuple[str, str], float] = {}
    exact_return_attained_by_edge: dict[tuple[str, str], float] = {}
    for root_id, root_leases in active_by_root.items():
        return_components = set()
        for lease in root_leases:
            if lease.parent_continuation_id is None:
                continue
            parent_key = (root_id, lease.parent_continuation_id)
            parent_lease = lease_by_key.get(parent_key)
            if parent_lease is not None and parent_key not in active:
                return_components.add(parent_lease.component_id)
                exact_return_parent_keys.add(parent_key)
                exact_return_sources_by_parent.setdefault(parent_key, set()).add(
                    lease.component_id
                )
        if return_components:
            exact_return_root_count += 1
            exact_return_root_mass += weights[root_id]
            source_components = {
                lease.component_id
                for lease in root_leases
                if lease.parent_continuation_id is not None
                and (root_id, lease.parent_continuation_id) in lease_by_key
                and (root_id, lease.parent_continuation_id) not in active
            }
            source_leases = {
                (lease.root_id, lease.continuation_id): lease
                for lease in root_leases
                if lease.parent_continuation_id is not None
                and (root_id, lease.parent_continuation_id) in lease_by_key
                and (root_id, lease.parent_continuation_id) not in active
            }
            for source_key, source_lease in sorted(source_leases.items()):
                exact_return_source_tokens_by_component[source_lease.component_id] = (
                    exact_return_source_tokens_by_component.get(
                        source_lease.component_id, 0
                    )
                    + materialized_tokens_by_key.get(source_key, 0)
                )
            source_share = weights[root_id] / len(source_components)
            for component_id in sorted(source_components):
                exact_return_source_by_component[component_id] = (
                    exact_return_source_by_component.get(component_id, 0.0)
                    + source_share
                )
            share = weights[root_id] / len(return_components)
            for component_id in sorted(return_components):
                exact_return_by_component[component_id] = (
                    exact_return_by_component.get(component_id, 0.0) + share
                )
                exact_return_count_by_component[component_id] = (
                    exact_return_count_by_component.get(component_id, 0.0)
                    + 1.0 / len(return_components)
                )
            edge_share = weights[root_id] / (
                len(source_components) * len(return_components)
            )
            for source_component in sorted(source_components):
                source_ordinals = [
                    max(1, lease.materialized_request_count)
                    for lease in source_leases.values()
                    if lease.component_id == source_component
                ]
                source_ordinal = sum(source_ordinals) / len(source_ordinals)
                for target_component in sorted(return_components):
                    edge = (source_component, target_component)
                    exact_return_root_by_edge[edge] = (
                        exact_return_root_by_edge.get(edge, 0.0) + edge_share
                    )
                    exact_return_attained_by_edge[edge] = (
                        exact_return_attained_by_edge.get(edge, 0.0)
                        + edge_share * source_ordinal
                    )
            continue
        share = weights[root_id] / len(root_leases)
        for lease in root_leases:
            fallback_progress_by_component[lease.component_id] = (
                fallback_progress_by_component.get(lease.component_id, 0.0) + share
            )

    suspended_by_root = {}
    for lease in leases:
        if (lease.root_id, lease.continuation_id) not in active:
            suspended_by_root.setdefault(lease.root_id, []).append(lease)
    residency_by_component = {}
    scope_values = {}
    retained_tokens_by_component: dict[str, int] = {}
    retained_tokens_by_scope: dict[str, int] = {}
    for root_id, root_leases in suspended_by_root.items():
        share = weights[root_id] / len(root_leases)
        for lease in root_leases:
            residency_by_component[lease.component_id] = (
                residency_by_component.get(lease.component_id, 0.0) + share
            )
            scope_values[lease.resource_scope_id] = share
            retained_tokens_by_component[lease.component_id] = (
                retained_tokens_by_component.get(lease.component_id, 0)
                + lease.last_completed_context_tokens
            )
            retained_tokens_by_scope[lease.resource_scope_id] = (
                lease.last_completed_context_tokens
            )

    exact_return_retained_by_component: dict[str, int] = {}
    exact_return_retained_by_edge: dict[tuple[str, str], float] = {}
    exact_return_scope_values: dict[str, float] = {}
    exact_parent_keys_by_root: dict[str, list[tuple[str, str]]] = {}
    for parent_key in sorted(exact_return_parent_keys):
        exact_parent_keys_by_root.setdefault(parent_key[0], []).append(parent_key)
    for root_id, parent_keys in exact_parent_keys_by_root.items():
        share = weights[root_id] / len(parent_keys)
        for parent_key in parent_keys:
            lease = lease_by_key[parent_key]
            exact_return_scope_values[lease.resource_scope_id] = share
    for parent_key in sorted(exact_return_parent_keys):
        lease = lease_by_key[parent_key]
        exact_return_retained_by_component[lease.component_id] = (
            exact_return_retained_by_component.get(lease.component_id, 0)
            + lease.last_completed_context_tokens
        )
        sources = exact_return_sources_by_parent[parent_key]
        share = lease.last_completed_context_tokens / len(sources)
        for source_component in sorted(sources):
            edge = (source_component, lease.component_id)
            exact_return_retained_by_edge[edge] = (
                exact_return_retained_by_edge.get(edge, 0.0) + share
            )

    # Request activity and continuation liveness are different clocks.  A
    # child lease remains materialized while its next LLM request is being
    # decided, so its return edge to a suspended parent must not disappear in
    # that request-free gap.  Keep this eventual MUST-return set private: it
    # authorizes retention, not an immediate successor-service prediction.
    must_return_parent_keys = {
        (lease.root_id, lease.parent_continuation_id)
        for lease in leases
        if lease.parent_continuation_id is not None
        and (lease.root_id, lease.parent_continuation_id) in lease_by_key
        and (lease.root_id, lease.parent_continuation_id) not in active
    }
    must_return_scope_values: dict[str, float] = {}
    must_return_scope_progress: dict[str, int] = {}
    must_parent_keys_by_root: dict[str, list[tuple[str, str]]] = {}
    for parent_key in sorted(must_return_parent_keys):
        must_parent_keys_by_root.setdefault(parent_key[0], []).append(parent_key)
    for root_id, parent_keys in must_parent_keys_by_root.items():
        share = weights[root_id] / len(parent_keys)
        for parent_key in parent_keys:
            parent_scope = lease_by_key[parent_key].resource_scope_id
            must_return_scope_values[parent_scope] = share
            must_return_scope_progress[parent_scope] = max(
                (
                    lease.materialized_request_count
                    for lease in leases
                    if lease.root_id == root_id
                    and lease.parent_continuation_id == parent_key[1]
                ),
                default=0,
            )
    must_return_root_by_edge: dict[tuple[str, str], float] = {}
    must_return_attained_by_edge: dict[tuple[str, str], float] = {}
    for root_id, parent_keys in must_parent_keys_by_root.items():
        target_components = {
            lease_by_key[parent_key].component_id for parent_key in parent_keys
        }
        source_components = {
            lease.component_id
            for lease in leases
            if lease.root_id == root_id
            and lease.parent_continuation_id is not None
            and (root_id, lease.parent_continuation_id) in must_return_parent_keys
        }
        edge_share = weights[root_id] / (
            len(source_components) * len(target_components)
        )
        for source_component in sorted(source_components):
            source_ordinals = [
                max(1, lease.materialized_request_count)
                for lease in leases
                if lease.root_id == root_id
                and lease.parent_continuation_id is not None
                and (root_id, lease.parent_continuation_id)
                in must_return_parent_keys
                and lease.component_id == source_component
            ]
            source_ordinal = sum(source_ordinals) / len(source_ordinals)
            for target_component in sorted(target_components):
                edge = (source_component, target_component)
                must_return_root_by_edge[edge] = (
                    must_return_root_by_edge.get(edge, 0.0) + edge_share
                )
                must_return_attained_by_edge[edge] = (
                    must_return_attained_by_edge.get(edge, 0.0)
                    + edge_share * source_ordinal
                )

    active_retained_by_component: dict[str, int] = {}
    for active_key in sorted(active):
        lease = lease_by_key[active_key]
        active_retained_by_component[lease.component_id] = (
            active_retained_by_component.get(lease.component_id, 0)
            + lease.last_completed_context_tokens
        )

    progress_mass = tuple(sorted(progress_by_component.items()))
    pressure = SemanticPressure(
        progress_mass=progress_mass,
        active_root_mass=sum(weights[root_id] for root_id in active_by_root),
    )
    residency_mass = tuple(sorted(residency_by_component.items()))
    semantic_body = {
        "schema_version": "ame.runtime-frontier-pressure.v1",
        "progress_mass": progress_mass,
        "attained_request_mass": tuple(
            sorted(attained_request_by_component.items())
        ),
        "active_root_mass": pressure.active_root_mass,
        "residency_mass": residency_mass,
        "active_root_count": len(active_by_root),
        "active_continuation_count": len(active),
        "suspended_root_count": len(suspended_by_root),
        "suspended_continuation_count": sum(
            len(value) for value in suspended_by_root.values()
        ),
        "unmatched_physical_request_count": unmatched_physical_request_count,
        "exact_return_successor_mass": tuple(sorted(exact_return_by_component.items())),
        "exact_return_successor_count": tuple(
            sorted(exact_return_count_by_component.items())
        ),
        "exact_return_source_mass": tuple(
            sorted(exact_return_source_by_component.items())
        ),
        "exact_return_root_mass": exact_return_root_mass,
        "fallback_progress_mass": tuple(sorted(fallback_progress_by_component.items())),
        "exact_return_root_count": exact_return_root_count,
        "exact_return_root_mass_by_edge": tuple(
            (source, target, mass)
            for (source, target), mass in sorted(exact_return_root_by_edge.items())
        ),
        "must_return_root_mass_by_edge": tuple(
            (source, target, mass)
            for (source, target), mass in sorted(must_return_root_by_edge.items())
        ),
        "realized_return_root_mass_by_edge": tuple(
            (source, target, mass)
            for (source, target), mass in sorted(
                realized_return_root_by_edge.items()
            )
        ),
        "must_return_attained_request_mass_by_edge": tuple(
            (source, target, mass)
            for (source, target), mass in sorted(
                must_return_attained_by_edge.items()
            )
        ),
        "realized_return_attained_request_mass_by_edge": tuple(
            (source, target, mass)
            for (source, target), mass in sorted(
                realized_return_attained_by_edge.items()
            )
        ),
        "retained_token_demand": tuple(sorted(retained_tokens_by_component.items())),
        "exact_return_retained_token_demand": tuple(
            sorted(exact_return_retained_by_component.items())
        ),
        "exact_return_source_materialized_token_demand": tuple(
            sorted(exact_return_source_tokens_by_component.items())
        ),
        "active_token_demand": tuple(sorted(active_tokens_by_component.items())),
        "active_retained_token_demand": tuple(
            sorted(active_retained_by_component.items())
        ),
        "exact_return_retained_token_demand_by_edge": tuple(
            (source, target, tokens)
            for (source, target), tokens in sorted(
                exact_return_retained_by_edge.items()
            )
        ),
    }
    identity_preimage = {
        "root_weights": weights,
        "bindings": [lease.__dict__ for lease in leases],
        "requests": raw_request_preimage,
        "current_events": event_preimage,
    }
    return RuntimeFrontierCompilation(
        pressure=pressure,
        residency_mass=residency_mass,
        private_scope_live_values=tuple(sorted(scope_values.items())),
        active_root_count=len(active_by_root),
        active_continuation_count=len(active),
        suspended_root_count=len(suspended_by_root),
        suspended_continuation_count=sum(
            len(value) for value in suspended_by_root.values()
        ),
        semantic_digest=_digest(semantic_body),
        identity_preimage_digest=_digest(identity_preimage),
        unmatched_physical_request_count=unmatched_physical_request_count,
        exact_return_successor_mass=tuple(sorted(exact_return_by_component.items())),
        exact_return_successor_count=tuple(
            sorted(exact_return_count_by_component.items())
        ),
        exact_return_source_mass=tuple(
            sorted(exact_return_source_by_component.items())
        ),
        exact_return_root_mass=exact_return_root_mass,
        fallback_progress_mass=tuple(sorted(fallback_progress_by_component.items())),
        exact_return_root_count=exact_return_root_count,
        exact_return_root_mass_by_edge=tuple(
            (source, target, mass)
            for (source, target), mass in sorted(exact_return_root_by_edge.items())
        ),
        must_return_root_mass_by_edge=tuple(
            (source, target, mass)
            for (source, target), mass in sorted(must_return_root_by_edge.items())
        ),
        realized_return_root_mass_by_edge=tuple(
            (source, target, mass)
            for (source, target), mass in sorted(
                realized_return_root_by_edge.items()
            )
        ),
        attained_request_mass=tuple(
            sorted(attained_request_by_component.items())
        ),
        must_return_attained_request_mass_by_edge=tuple(
            (source, target, mass)
            for (source, target), mass in sorted(
                must_return_attained_by_edge.items()
            )
        ),
        realized_return_attained_request_mass_by_edge=tuple(
            (source, target, mass)
            for (source, target), mass in sorted(
                realized_return_attained_by_edge.items()
            )
        ),
        retained_token_demand=tuple(sorted(retained_tokens_by_component.items())),
        exact_return_retained_token_demand=tuple(
            sorted(exact_return_retained_by_component.items())
        ),
        exact_return_source_materialized_token_demand=tuple(
            sorted(exact_return_source_tokens_by_component.items())
        ),
        private_scope_retained_tokens=tuple(sorted(retained_tokens_by_scope.items())),
        active_token_demand=tuple(sorted(active_tokens_by_component.items())),
        active_retained_token_demand=tuple(
            sorted(active_retained_by_component.items())
        ),
        exact_return_retained_token_demand_by_edge=tuple(
            (source, target, tokens)
            for (source, target), tokens in sorted(
                exact_return_retained_by_edge.items()
            )
        ),
        exact_return_scope_live_values=tuple(sorted(exact_return_scope_values.items())),
        must_return_scope_live_values=tuple(sorted(must_return_scope_values.items())),
        must_return_scope_attained_progress=tuple(
            sorted(must_return_scope_progress.items())
        ),
    )
