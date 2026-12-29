"""Compile online continuation bindings into an identity-free semantic state.

The projection is deliberately smaller than a reconstructed agent trace.  It
uses only continuation metadata that has materialized at the resource boundary
and retains roots as the unit of objective weight.  It neither reads CMM
telemetry nor predicts a future continuation.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

from .types import SemanticError, canonical_digest


class SemanticProjectionError(SemanticError):
    """Raised when an online binding table cannot form a sound projection."""


def _nonempty(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise SemanticProjectionError(f"{name} must be a nonempty string")
    return value


def _finite_weight(name: str, value: Any) -> float:
    try:
        result = float(value)
    except (TypeError, ValueError) as exc:
        raise SemanticProjectionError(f"{name} must be numeric") from exc
    if not math.isfinite(result) or result <= 0:
        raise SemanticProjectionError(f"{name} must be finite and positive")
    return result


def _canonical_copy(value: Any) -> Any:
    try:
        return json.loads(
            json.dumps(
                value,
                sort_keys=True,
                separators=(",", ":"),
                ensure_ascii=False,
                allow_nan=False,
            )
        )
    except (TypeError, ValueError) as exc:
        raise SemanticProjectionError("projection input must be finite JSON") from exc


@dataclass(frozen=True)
class PrefixSemanticProjection:
    """One immutable ``Sem_k`` value and its separately scoped audit binding."""

    aggregate_json: str
    component_json: str
    cohort_json: str
    current_event_json: str
    semantic_digest: str
    identity_preimage_digest: str

    @property
    def aggregate(self) -> Mapping[str, Any]:
        return json.loads(self.aggregate_json)

    @property
    def components(self) -> Mapping[str, Any]:
        return json.loads(self.component_json)

    @property
    def root_cohorts(self) -> Sequence[Mapping[str, Any]]:
        return json.loads(self.cohort_json)

    @property
    def current_event(self) -> Mapping[str, Any]:
        return json.loads(self.current_event_json)

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.prefix-semantic-projection.v1",
            "information_boundary": "ONLINE_MATERIALIZED_PREFIX_ONLY",
            "objective_conservation_unit": "ROOT",
            "aggregate": self.aggregate,
            "components": self.components,
            "root_cohorts": self.root_cohorts,
            "current_event": self.current_event,
            "semantic_digest": self.semantic_digest,
            "identity_preimage_digest": self.identity_preimage_digest,
        }


@dataclass(frozen=True)
class _Binding:
    root_id: str
    continuation_id: str
    component_id: str
    role: str
    parent_id: str | None
    materialized_request_count: int


def _normalize_event(value: Mapping[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    allowed = {
        "application_role",
        "target_component_id",
        "continuation_request_ordinal",
        "has_parent_application",
        "message_count",
        "serialized_chars",
        "requested_generation_bound_tokens",
    }
    unexpected = sorted(set(value) - allowed)
    if unexpected:
        raise SemanticProjectionError(
            f"current event contains non-semantic or unapproved fields: {unexpected}"
        )
    result = _canonical_copy(dict(value))
    if "application_role" in result:
        _nonempty("current event application_role", result["application_role"])
    if "target_component_id" in result:
        _nonempty("current event target_component_id", result["target_component_id"])
    for name in (
        "continuation_request_ordinal",
        "message_count",
        "serialized_chars",
        "requested_generation_bound_tokens",
    ):
        if name not in result or result[name] is None:
            continue
        if (
            not isinstance(result[name], int)
            or isinstance(result[name], bool)
            or result[name] < 0
        ):
            raise SemanticProjectionError(
                f"current event {name} must be a nonnegative integer"
            )
    if "has_parent_application" in result and not isinstance(
        result["has_parent_application"], bool
    ):
        raise SemanticProjectionError(
            "current event has_parent_application must be boolean"
        )
    return result


def compile_prefix_semantic_projection(
    resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    root_weights: Mapping[str, float],
    current_event: Mapping[str, Any] | None = None,
    require_live_parent_bindings: bool = True,
) -> PrefixSemanticProjection:
    """Lower an online lease snapshot into root-conserving ``Sem_k``.

    Raw root, continuation, and backend-session identities participate only in
    ``identity_preimage_digest``.  The semantic digest covers de-identified
    aggregates, component exposure, and root-shape cohorts.
    """

    if not isinstance(resource_scope_bindings, Mapping):
        raise SemanticProjectionError("resource_scope_bindings must be a mapping")
    weights = {
        _nonempty("root_id", root_id): _finite_weight("root_weight", weight)
        for root_id, weight in root_weights.items()
    }
    if not weights:
        raise SemanticProjectionError("root_weights must not be empty")

    bindings = []  # type: list[_Binding]
    seen = set()  # type: set[tuple[str, str]]
    raw_preimage = []  # type: list[Mapping[str, Any]]
    for component_id, raw_rows in sorted(resource_scope_bindings.items()):
        component = _nonempty("component_id", component_id)
        if not isinstance(raw_rows, Sequence) or isinstance(raw_rows, (str, bytes)):
            raise SemanticProjectionError("component bindings must be a sequence")
        for raw in raw_rows:
            if not isinstance(raw, Mapping):
                raise SemanticProjectionError("binding row must be a mapping")
            root_id = _nonempty("binding root_id", raw.get("root_id"))
            continuation_id = _nonempty(
                "application_continuation_id",
                raw.get("application_continuation_id"),
            )
            role = _nonempty("application_role", raw.get("application_role"))
            parent_raw = raw.get("parent_application_continuation_id")
            parent_id = (
                None
                if parent_raw is None
                else _nonempty("parent_application_continuation_id", parent_raw)
            )
            count = raw.get("materialized_request_count")
            if not isinstance(count, int) or isinstance(count, bool) or count <= 0:
                raise SemanticProjectionError(
                    "materialized_request_count must be a positive integer"
                )
            key = (root_id, continuation_id)
            if key in seen:
                raise SemanticProjectionError(
                    f"continuation is bound more than once: {key}"
                )
            seen.add(key)
            bindings.append(
                _Binding(
                    root_id=root_id,
                    continuation_id=continuation_id,
                    component_id=component,
                    role=role,
                    parent_id=parent_id,
                    materialized_request_count=count,
                )
            )
            raw_preimage.append(
                {
                    "component_id": component,
                    "binding": _canonical_copy(dict(raw)),
                }
            )

    roots_seen = {item.root_id for item in bindings}
    if roots_seen != set(weights):
        raise SemanticProjectionError(
            "binding/root-weight coverage mismatch: "
            f"missing={sorted(set(weights) - roots_seen)} "
            f"extra={sorted(roots_seen - set(weights))}"
        )
    by_root = {}  # type: dict[str, list[_Binding]]
    for item in bindings:
        by_root.setdefault(item.root_id, []).append(item)

    component_acc = {}  # type: dict[str, dict[str, Any]]
    cohort_acc = {}  # type: dict[str, dict[str, Any]]
    live_edge_count = 0
    roots_with_live_parent_child = 0
    referenced_parent_count = 0
    for root_id, rows in sorted(by_root.items()):
        rows_by_id = {item.continuation_id: item for item in rows}
        parent_ids = {item.parent_id for item in rows if item.parent_id is not None}
        missing_parents = sorted(parent_ids - set(rows_by_id))
        if require_live_parent_bindings and missing_parents:
            raise SemanticProjectionError(
                "child continuation lacks a live parent binding within root"
            )
        edges = [
            item for item in rows if item.parent_id is not None and item.parent_id in rows_by_id
        ]
        live_edge_count += len(edges)
        roots_with_live_parent_child += bool(edges)
        referenced_parent_count += len(parent_ids & set(rows_by_id))
        child_counts = {}  # type: dict[str, int]
        for child in edges:
            assert child.parent_id is not None
            child_counts[child.parent_id] = child_counts.get(child.parent_id, 0) + 1

        descriptors = []
        for item in rows:
            parent = rows_by_id.get(item.parent_id or "")
            descriptors.append(
                {
                    "application_role": item.role,
                    "component_id": item.component_id,
                    "materialized_request_count": item.materialized_request_count,
                    "has_parent": item.parent_id is not None,
                    "parent_is_live": parent is not None,
                    "parent_role": None if parent is None else parent.role,
                    "parent_component_id": (
                        None if parent is None else parent.component_id
                    ),
                    "live_child_count": child_counts.get(item.continuation_id, 0),
                }
            )
        descriptors.sort(
            key=lambda item: json.dumps(item, sort_keys=True, separators=(",", ":"))
        )
        shape = {
            "live_continuations": descriptors,
            "live_parent_child_edge_count": len(edges),
        }
        shape_digest = canonical_digest(shape)
        cohort = cohort_acc.setdefault(
            shape_digest,
            {
                "cohort_id": shape_digest,
                "root_count": 0,
                "root_weight_sum": 0.0,
                "shape": shape,
            },
        )
        cohort["root_count"] += 1
        cohort["root_weight_sum"] += weights[root_id]

        for component_id in sorted({item.component_id for item in rows}):
            members = [item for item in rows if item.component_id == component_id]
            acc = component_acc.setdefault(
                component_id,
                {
                    "exposed_root_count": 0,
                    "exposed_root_weight_sum": 0.0,
                    "live_continuation_count": 0,
                    "materialized_request_count_sum": 0,
                    "suspended_parent_continuation_count": 0,
                    "child_continuation_count": 0,
                    "roles": {},
                },
            )
            acc["exposed_root_count"] += 1
            acc["exposed_root_weight_sum"] += weights[root_id]
            acc["live_continuation_count"] += len(members)
            acc["materialized_request_count_sum"] += sum(
                item.materialized_request_count for item in members
            )
            acc["suspended_parent_continuation_count"] += sum(
                item.continuation_id in child_counts for item in members
            )
            acc["child_continuation_count"] += sum(
                item.parent_id is not None for item in members
            )
            for item in members:
                roles = acc["roles"]
                roles[item.role] = roles.get(item.role, 0) + 1

    counts = [item.materialized_request_count for item in bindings]
    aggregate = {
        "open_root_count": len(weights),
        "root_weight_sum": sum(weights.values()),
        "live_continuation_count": len(bindings),
        "live_parent_child_edge_count": live_edge_count,
        "referenced_live_parent_count": referenced_parent_count,
        "roots_with_live_parent_child": roots_with_live_parent_child,
        "materialized_request_count_sum": sum(counts),
        "materialized_request_count_min": min(counts),
        "materialized_request_count_max": max(counts),
        "materialized_request_count_mean": sum(counts) / len(counts),
    }
    components = {
        key: component_acc[key] for key in sorted(component_acc)
    }
    cohorts = [cohort_acc[key] for key in sorted(cohort_acc)]
    event = _normalize_event(current_event)
    semantic_body = {
        "schema_version": "ame.prefix-semantic-projection.v1",
        "aggregate": aggregate,
        "components": components,
        "root_cohorts": cohorts,
        "current_event": event,
    }
    return PrefixSemanticProjection(
        aggregate_json=json.dumps(aggregate, sort_keys=True, separators=(",", ":")),
        component_json=json.dumps(components, sort_keys=True, separators=(",", ":")),
        cohort_json=json.dumps(cohorts, sort_keys=True, separators=(",", ":")),
        current_event_json=json.dumps(event, sort_keys=True, separators=(",", ":")),
        semantic_digest=canonical_digest(semantic_body),
        identity_preimage_digest=canonical_digest(
            {
                "root_weights": weights,
                "resource_scope_bindings": raw_preimage,
            }
        ),
    )
