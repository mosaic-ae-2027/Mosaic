"""Root-global compilation of continuation liveness into component leases.

The factor compiler determines whether a continuation protects state or has
become release-authorized.  This module joins that logical result with an
OS-owned resource-scope binding.  It remains non-actuating: the output may
authorize a CMM retirement request, but contains no connector or budget call.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

from .compiler import CompiledCut
from .types import SemanticError, canonical_digest


def _require_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SemanticError(f"{name} must be a nonempty string")


@dataclass(frozen=True)
class ResourceScopeBinding:
    """Bind one continuation lease to CMM-private state identity."""

    root_id: str
    continuation_id: str
    component_instance_id: str
    resource_scope_id: str

    def __post_init__(self) -> None:
        for name in (
            "root_id",
            "continuation_id",
            "component_instance_id",
            "resource_scope_id",
        ):
            _require_id(name, getattr(self, name))

    def to_mapping(self) -> Mapping[str, str]:
        return {
            "root_id": self.root_id,
            "continuation_id": self.continuation_id,
            "component_instance_id": self.component_instance_id,
            "resource_scope_id": self.resource_scope_id,
        }


@dataclass(frozen=True)
class ComponentLeaseState:
    component_instance_id: str
    protected_scope_ids: tuple[str, ...]
    release_authorized_scope_ids: tuple[str, ...]
    protected_continuation_ids: tuple[str, ...]
    release_authorized_continuation_ids: tuple[str, ...]
    coverage_complete: bool
    component_quiescent: bool
    component_retirement_authorized: bool
    digest: str

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "component_instance_id": self.component_instance_id,
            "protected_scope_ids": list(self.protected_scope_ids),
            "release_authorized_scope_ids": list(
                self.release_authorized_scope_ids
            ),
            "protected_continuation_ids": list(
                self.protected_continuation_ids
            ),
            "release_authorized_continuation_ids": list(
                self.release_authorized_continuation_ids
            ),
            "coverage_complete": self.coverage_complete,
            "component_quiescent": self.component_quiescent,
            "component_retirement_authorized": (
                self.component_retirement_authorized
            ),
            "digest": self.digest,
        }


@dataclass(frozen=True)
class CompiledLeaseCut:
    source_compiled_cut_digest: str
    components: tuple[ComponentLeaseState, ...]
    bindings: tuple[ResourceScopeBinding, ...]
    digest: str

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.compiled-lease-cut.v1",
            "source_compiled_cut_digest": self.source_compiled_cut_digest,
            "components": [item.to_mapping() for item in self.components],
            "bindings": [item.to_mapping() for item in self.bindings],
            "digest": self.digest,
        }


def compile_component_leases(
    cut: CompiledCut,
    bindings: Sequence[ResourceScopeBinding],
    *,
    covered_component_instance_ids: Sequence[str],
    require_all_continuations_bound: bool = True,
) -> CompiledLeaseCut:
    """Aggregate continuation leases across every root in ``cut``.

    A shared scope remains protected while *any* bound continuation is live.
    It becomes release-authorized only after all of its leases are released.
    Component-wide retirement additionally requires explicit coverage for the
    component and at least one released scope; an empty or partially bound cut
    never authorizes retirement.
    """

    roots = {root.root_id: root for root in cut.roots}
    lifecycle: dict[tuple[str, str], str] = {}
    for root in cut.roots:
        for continuation_id in root.protected_continuations:
            lifecycle[(root.root_id, continuation_id)] = "PROTECTED"
        for continuation_id in root.release_authorized_continuations:
            key = (root.root_id, continuation_id)
            if key in lifecycle:
                raise SemanticError(
                    f"continuation is both protected and released: {key}"
                )
            lifecycle[key] = "RELEASE_AUTHORIZED"

    covered_components = tuple(
        sorted({str(item) for item in covered_component_instance_ids})
    )
    for component_id in covered_components:
        _require_id("covered component_instance_id", component_id)

    ordered_bindings = tuple(
        sorted(
            bindings,
            key=lambda item: (
                item.component_instance_id,
                item.resource_scope_id,
                item.root_id,
                item.continuation_id,
            ),
        )
    )
    if len(set(ordered_bindings)) != len(ordered_bindings):
        raise SemanticError("duplicate resource-scope binding")

    bound_continuations: set[tuple[str, str]] = set()
    scope_states: dict[tuple[str, str], list[tuple[str, str]]] = {}
    for binding in ordered_bindings:
        if binding.root_id not in roots:
            raise SemanticError(
                f"binding references unknown root: {binding.root_id}"
            )
        key = (binding.root_id, binding.continuation_id)
        state = lifecycle.get(key)
        if state is None:
            raise SemanticError(
                "binding references continuation absent from compiled lifecycle: "
                f"{key}"
            )
        if binding.component_instance_id not in covered_components:
            raise SemanticError(
                "binding component is not declared covered: "
                f"{binding.component_instance_id}"
            )
        bound_continuations.add(key)
        scope_states.setdefault(
            (binding.component_instance_id, binding.resource_scope_id), []
        ).append((binding.continuation_id, state))

    if require_all_continuations_bound:
        missing = sorted(set(lifecycle) - bound_continuations)
        if missing:
            raise SemanticError(
                f"compiled lifecycle has unbound continuations: {missing}"
            )

    components = []
    for component_id in covered_components:
        protected_scopes = []
        released_scopes = []
        protected_continuations = set()
        released_continuations = set()
        component_scope_count = 0
        for (bound_component, scope_id), leases in sorted(
            scope_states.items()
        ):
            if bound_component != component_id:
                continue
            component_scope_count += 1
            live = [item for item in leases if item[1] == "PROTECTED"]
            if live:
                protected_scopes.append(scope_id)
                protected_continuations.update(item[0] for item in live)
            else:
                released_scopes.append(scope_id)
                released_continuations.update(item[0] for item in leases)
        coverage_complete = component_scope_count > 0
        component_quiescent = coverage_complete and not protected_scopes
        retirement_authorized = component_quiescent and bool(released_scopes)
        payload = {
            "component_instance_id": component_id,
            "protected_scope_ids": protected_scopes,
            "release_authorized_scope_ids": released_scopes,
            "protected_continuation_ids": sorted(protected_continuations),
            "release_authorized_continuation_ids": sorted(
                released_continuations
            ),
            "coverage_complete": coverage_complete,
            "component_quiescent": component_quiescent,
            "component_retirement_authorized": retirement_authorized,
        }
        components.append(
            ComponentLeaseState(
                component_instance_id=component_id,
                protected_scope_ids=tuple(protected_scopes),
                release_authorized_scope_ids=tuple(released_scopes),
                protected_continuation_ids=tuple(
                    sorted(protected_continuations)
                ),
                release_authorized_continuation_ids=tuple(
                    sorted(released_continuations)
                ),
                coverage_complete=coverage_complete,
                component_quiescent=component_quiescent,
                component_retirement_authorized=retirement_authorized,
                digest=canonical_digest(payload),
            )
        )

    payload = {
        "schema_version": "ame.compiled-lease-cut.v1",
        "source_compiled_cut_digest": cut.digest,
        "component_digests": [item.digest for item in components],
        "bindings": [item.to_mapping() for item in ordered_bindings],
    }
    return CompiledLeaseCut(
        source_compiled_cut_digest=cut.digest,
        components=tuple(components),
        bindings=ordered_bindings,
        digest=canonical_digest(payload),
    )
