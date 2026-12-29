"""Lower role-level MAY_CALL declarations to component-opaque AMS effects.

The program declaration names roles because that is the stable source-level
interface.  The factor compiler joins those roles with the deployment route,
collapses roles that share one component, and publishes only component
instance identifiers to the global allocator.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Mapping, Sequence, Tuple


class ProgramEffectCompilerError(ValueError):
    pass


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
        raise ProgramEffectCompilerError(
            "program effects must be finite canonical JSON"
        ) from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ProgramEffectCompilerError(f"{name} must be a nonempty string")
    return value


@dataclass(frozen=True)
class ComponentMayCallEffect:
    source_component_id: str
    target_component_ids: Tuple[str, ...]
    declaration_digest: str

    def __post_init__(self) -> None:
        _text("source component", self.source_component_id)
        if not self.target_component_ids:
            raise ProgramEffectCompilerError("MAY_CALL target set is empty")
        if len(set(self.target_component_ids)) != len(self.target_component_ids):
            raise ProgramEffectCompilerError("MAY_CALL target is duplicated")
        for target in self.target_component_ids:
            _text("target component", target)
            if target == self.source_component_id:
                raise ProgramEffectCompilerError(
                    "same-component calls do not affect global allocation"
                )
        _text("declaration digest", self.declaration_digest)

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": "ame.component-may-call-effect.v1",
            "effect": "MAY_CALL",
            "source_component_id": self.source_component_id,
            "target_component_ids": list(self.target_component_ids),
            "declaration_digest": self.declaration_digest,
            "source_role_names_exposed": False,
            "component_type_exposed": False,
            "branch_probability_present": False,
        }


def compile_component_may_call_effects(
    declaration: Mapping[str, Any],
    *,
    role_to_component: Mapping[str, str],
) -> Tuple[ComponentMayCallEffect, ...]:
    """Compile source roles to a de-duplicated component relation.

    Multiple callable roles may route to the same inference engine.  They are
    one global memory alternative, not additive work.  Empty or same-component
    relations are intentionally erased because they cannot affect a GMM.
    """

    if declaration.get("schema_version") != "ame.program-effects.v1":
        raise ProgramEffectCompilerError("unexpected program-effect schema")
    routes = {
        _text("role", role): _text("component", component)
        for role, component in role_to_component.items()
    }
    if not routes:
        raise ProgramEffectCompilerError("role route is empty")
    raw_effects = declaration.get("effects")
    if not isinstance(raw_effects, Sequence) or isinstance(
        raw_effects, (str, bytes)
    ):
        raise ProgramEffectCompilerError("effects must be a sequence")
    by_source: dict[str, set[str]] = {}
    source_preimages: dict[str, list[Mapping[str, Any]]] = {}
    for raw in raw_effects:
        if not isinstance(raw, Mapping):
            raise ProgramEffectCompilerError("effect must be an object")
        if raw.get("op") != "MAY_CALL":
            raise ProgramEffectCompilerError("only MAY_CALL is supported")
        source_role = _text("source role", raw.get("source_role"))
        if source_role not in routes:
            raise ProgramEffectCompilerError("source role has no component route")
        targets = raw.get("target_roles")
        if not isinstance(targets, Sequence) or isinstance(targets, (str, bytes)):
            raise ProgramEffectCompilerError("target_roles must be a sequence")
        source_component = routes[source_role]
        target_components = set()
        for raw_target in targets:
            target_role = _text("target role", raw_target)
            if target_role not in routes:
                raise ProgramEffectCompilerError(
                    "MAY_CALL target role has no component route"
                )
            target_component = routes[target_role]
            if target_component != source_component:
                target_components.add(target_component)
        if not target_components:
            continue
        by_source.setdefault(source_component, set()).update(target_components)
        source_preimages.setdefault(source_component, []).append(dict(raw))

    return tuple(
        ComponentMayCallEffect(
            source_component_id=source,
            target_component_ids=tuple(sorted(targets)),
            declaration_digest=_digest(
                {
                    "source_component_id": source,
                    "source_effects": source_preimages[source],
                    "target_component_ids": sorted(targets),
                }
            ),
        )
        for source, targets in sorted(by_source.items())
    )
