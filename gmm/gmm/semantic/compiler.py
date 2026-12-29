"""Root-preserving recursive factor compiler for AME semantic cuts."""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from typing import Mapping, Optional, Sequence, Tuple

from .types import (
    ContinuationState,
    EffectNode,
    EffectOp,
    SemanticCut,
    SemanticError,
    ValueStatus,
    canonical_digest,
)


@dataclass(frozen=True)
class FactorMember:
    factor_id: str
    root_id: str
    node_path: str
    join_path: Tuple[str, ...]
    join_path_digest: str
    component_class: Optional[str]
    operation_class: Optional[str]
    continuation_id: Optional[str]
    effect_instance_id: Optional[str]
    value_status: ValueStatus
    materialized: bool
    horizon_admitted: bool
    effect_source_digest: str
    effect_payload_json: str
    response_value_admissible: bool
    protects_continuation_state: bool

    @property
    def effect_payload(self) -> Mapping[str, object]:
        """Return a defensive copy of the component-owned request shape."""

        return json.loads(self.effect_payload_json)

    def to_mapping(self) -> Mapping[str, object]:
        member = {
            "factor_id": self.factor_id,
            "root_id": self.root_id,
            "node_path": self.node_path,
            "join_path": list(self.join_path),
            "join_path_digest": self.join_path_digest,
            "component_class": self.component_class,
            "operation_class": self.operation_class,
            "continuation_id": self.continuation_id,
            "effect_instance_id": self.effect_instance_id,
            "value_status": self.value_status.value,
            "materialized": self.materialized,
            "effect_source_digest": self.effect_source_digest,
            "effect_payload": self.effect_payload,
            "response_value_admissible": self.response_value_admissible,
            "protects_continuation_state": self.protects_continuation_state,
        }
        if self.horizon_admitted:
            member["horizon_admitted"] = True
        return member


@dataclass(frozen=True)
class CompiledExpression:
    op: EffectOp
    factor_id: Optional[str] = None
    fixed_duration_ms: float = 0.0
    children: Tuple["CompiledExpression", ...] = ()

    def to_mapping(self) -> Mapping[str, object]:
        if self.op is EffectOp.STAGE:
            return {"op": self.op.value, "factor_id": self.factor_id}
        if self.op is EffectOp.FIXED:
            return {
                "op": self.op.value,
                "fixed_duration_ms": self.fixed_duration_ms,
            }
        return {
            "op": self.op.value,
            "children": [child.to_mapping() for child in self.children],
        }

    def compose(
        self,
        member_terminal_samples_ms: Mapping[str, Sequence[float]],
        *,
        sample_count: Optional[int] = None,
    ) -> Tuple[float, ...]:
        """Compose matched member terminals through recursive effect semantics."""

        inferred = {
            len(values) for values in member_terminal_samples_ms.values()
        }
        if len(inferred) > 1:
            raise SemanticError("member response sample cardinalities do not match")
        if sample_count is None:
            sample_count = next(iter(inferred), 1)
        if sample_count <= 0:
            raise SemanticError("sample_count must be positive")
        if inferred and next(iter(inferred)) != sample_count:
            raise SemanticError("explicit sample_count does not match member responses")

        def visit(node: "CompiledExpression") -> Tuple[float, ...]:
            if node.op is EffectOp.STAGE:
                if node.factor_id not in member_terminal_samples_ms:
                    raise SemanticError("missing response for factor: %s" % node.factor_id)
                values = tuple(
                    float(value) for value in member_terminal_samples_ms[node.factor_id]
                )
                if any(not math.isfinite(value) or value < 0 for value in values):
                    raise SemanticError("factor response must be finite and nonnegative")
                return values
            if node.op is EffectOp.FIXED:
                return (float(node.fixed_duration_ms),) * sample_count
            child_values = [visit(child) for child in node.children]
            if node.op is EffectOp.SEQ:
                if not child_values:
                    return (0.0,) * sample_count
                return tuple(sum(values) for values in zip(*child_values))
            if node.op is EffectOp.ALL:
                return tuple(max(values) for values in zip(*child_values))
            if node.op is EffectOp.ANY:
                return tuple(min(values) for values in zip(*child_values))
            raise SemanticError("unsupported compiled effect op: %s" % node.op)

        return visit(self)

    def compose_with_readiness(
        self,
        member_terminal_samples_ms: Mapping[str, Sequence[float]],
        member_ready_at_samples_ms: Mapping[str, Sequence[float]],
        *,
        sample_count: Optional[int] = None,
    ) -> Tuple[float, ...]:
        """Compose absolute completion times with factor readiness barriers.

        A shared component transition publishes when that component becomes
        ready relative to the decision cut.  The program determines whether
        that barrier is exposed or hidden by earlier/parallel work:

        ``stage = max(program_ready, component_ready) + service``.

        This avoids both adding a shared transition once per factor and adding
        it unconditionally after an ALL/ANY root has already completed.
        """

        cardinalities = {
            len(values)
            for values in (
                *member_terminal_samples_ms.values(),
                *member_ready_at_samples_ms.values(),
            )
        }
        if len(cardinalities) > 1:
            raise SemanticError(
                "member response/readiness sample cardinalities do not match"
            )
        if sample_count is None:
            sample_count = next(iter(cardinalities), 1)
        if sample_count <= 0:
            raise SemanticError("sample_count must be positive")
        if cardinalities and next(iter(cardinalities)) != sample_count:
            raise SemanticError(
                "explicit sample_count does not match member readiness"
            )

        def values_for(
            source: Mapping[str, Sequence[float]],
            factor_id: str,
            *,
            default: float | None = None,
        ) -> Tuple[float, ...]:
            if factor_id not in source:
                if default is None:
                    raise SemanticError("missing response for factor: %s" % factor_id)
                return (default,) * sample_count
            values = tuple(float(value) for value in source[factor_id])
            if any(not math.isfinite(value) or value < 0 for value in values):
                raise SemanticError(
                    "factor response/readiness must be finite and nonnegative"
                )
            return values

        def visit(
            node: "CompiledExpression", ready: Tuple[float, ...]
        ) -> Tuple[float, ...]:
            if node.op is EffectOp.STAGE:
                assert node.factor_id is not None
                service = values_for(
                    member_terminal_samples_ms, node.factor_id
                )
                component_ready = values_for(
                    member_ready_at_samples_ms,
                    node.factor_id,
                    default=0.0,
                )
                return tuple(
                    max(program_ready, physical_ready) + duration
                    for program_ready, physical_ready, duration in zip(
                        ready, component_ready, service
                    )
                )
            if node.op is EffectOp.FIXED:
                return tuple(
                    value + float(node.fixed_duration_ms) for value in ready
                )
            if node.op is EffectOp.SEQ:
                result = ready
                for child in node.children:
                    result = visit(child, result)
                return result
            child_values = [visit(child, ready) for child in node.children]
            if node.op is EffectOp.ALL:
                return tuple(max(values) for values in zip(*child_values))
            if node.op is EffectOp.ANY:
                return tuple(min(values) for values in zip(*child_values))
            raise SemanticError("unsupported compiled effect op: %s" % node.op)

        return visit(self, (0.0,) * sample_count)


@dataclass(frozen=True)
class CompiledRoot:
    root_id: str
    semantic_epoch: int
    root_weight: float
    expression: CompiledExpression
    members: Tuple[FactorMember, ...]
    protected_continuations: Tuple[str, ...]
    release_authorized_continuations: Tuple[str, ...]
    digest: str

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "root_id": self.root_id,
            "semantic_epoch": self.semantic_epoch,
            "root_weight": self.root_weight,
            "expression": self.expression.to_mapping(),
            "members": [member.to_mapping() for member in self.members],
            "protected_continuations": list(self.protected_continuations),
            "release_authorized_continuations": list(
                self.release_authorized_continuations
            ),
            "digest": self.digest,
        }

    def compose(
        self,
        member_terminal_samples_ms: Mapping[str, Sequence[float]],
        *,
        sample_count: Optional[int] = None,
    ) -> Tuple[float, ...]:
        return self.expression.compose(
            member_terminal_samples_ms, sample_count=sample_count
        )

    def compose_with_readiness(
        self,
        member_terminal_samples_ms: Mapping[str, Sequence[float]],
        member_ready_at_samples_ms: Mapping[str, Sequence[float]],
        *,
        sample_count: Optional[int] = None,
    ) -> Tuple[float, ...]:
        return self.expression.compose_with_readiness(
            member_terminal_samples_ms,
            member_ready_at_samples_ms,
            sample_count=sample_count,
        )


@dataclass(frozen=True)
class CompiledCut:
    cut_id: str
    source_cut_digest: str
    roots: Tuple[CompiledRoot, ...]
    members: Tuple[FactorMember, ...]
    digest: str

    def to_mapping(self) -> Mapping[str, object]:
        return {
            "schema_version": "ame.compiled-cut.v1",
            "cut_id": self.cut_id,
            "source_cut_digest": self.source_cut_digest,
            "roots": [root.to_mapping() for root in self.roots],
            "digest": self.digest,
        }


def _path_text(path: Tuple[int, ...]) -> str:
    return ".".join(map(str, path)) or "root"


def _compile_root(root: object) -> CompiledRoot:
    states = {
        item.context.continuation_id: item.state for item in root.continuations
    }
    members = []  # type: list[FactorMember]

    def visit(
        node: EffectNode,
        path: Tuple[int, ...],
        join_path: Tuple[str, ...],
    ) -> CompiledExpression:
        path_text = _path_text(path)
        if node.op is EffectOp.STAGE:
            state = states.get(node.continuation_id)
            if state is ContinuationState.DEAD:
                raise SemanticError(
                    "DEAD continuation remains in root effect: %s" % node.continuation_id
                )
            factor_id = "%s:%s" % (root.root_id, path_text)
            # Materialization and value uncertainty are independent axes.  A
            # dispatched request may carry a response distribution.  An
            # unmaterialized suffix is estimable only when the horizon policy
            # explicitly admits it; that admission affects value but does not
            # turn the factor into a lifecycle fact.
            admissible = (
                (node.materialized or node.horizon_admitted)
                and node.value_status is not ValueStatus.UNKNOWN
            )
            payload = node.to_mapping()
            member = FactorMember(
                factor_id=factor_id,
                root_id=root.root_id,
                node_path=path_text,
                join_path=join_path,
                join_path_digest=canonical_digest(
                    {"root_id": root.root_id, "join_path": join_path}
                ),
                component_class=node.component_class,
                operation_class=node.operation_class,
                continuation_id=node.continuation_id,
                effect_instance_id=node.effect_instance_id,
                value_status=node.value_status,
                materialized=node.materialized,
                horizon_admitted=node.horizon_admitted,
                effect_source_digest=node.source_digest,
                effect_payload_json=json.dumps(
                    payload,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                ),
                response_value_admissible=admissible,
                protects_continuation_state=(
                    state.protects_state if state is not None else False
                ),
            )
            members.append(member)
            return CompiledExpression(op=EffectOp.STAGE, factor_id=factor_id)
        if node.op is EffectOp.FIXED:
            return CompiledExpression(
                op=EffectOp.FIXED, fixed_duration_ms=node.fixed_duration_ms
            )
        return CompiledExpression(
            op=node.op,
            children=tuple(
                visit(
                    child,
                    (*path, index),
                    (*join_path, "%s[%d]" % (node.op.value, index)),
                )
                for index, child in enumerate(node.children)
            ),
        )

    expression = visit(root.effect, (), ())
    protected = tuple(
        sorted(
            continuation_id
            for continuation_id, state in states.items()
            if state.protects_state
        )
    )
    released = tuple(
        sorted(
            continuation_id
            for continuation_id, state in states.items()
            if not state.protects_state
        )
    )
    payload = {
        "root_id": root.root_id,
        "semantic_epoch": root.semantic_epoch,
        "root_weight": root.root_weight,
        "effect": root.effect.semantic_mapping(),
        "members": [member.to_mapping() for member in members],
        "protected_continuations": protected,
        "release_authorized_continuations": released,
    }
    return CompiledRoot(
        root_id=root.root_id,
        semantic_epoch=root.semantic_epoch,
        root_weight=root.root_weight,
        expression=expression,
        members=tuple(members),
        protected_continuations=protected,
        release_authorized_continuations=released,
        digest=canonical_digest(payload),
    )


def compile_cut(cut: SemanticCut) -> CompiledCut:
    """Compile all roots independently, then aggregate roots exactly once."""

    roots = tuple(_compile_root(root) for root in cut.roots)
    members = tuple(member for root in roots for member in root.members)
    payload = {
        "schema_version": "ame.compiled-cut.v1",
        "cut_id": cut.cut_id,
        "source_cut_digest": cut.digest,
        "root_digests": [root.digest for root in roots],
    }
    return CompiledCut(
        cut_id=cut.cut_id,
        source_cut_digest=cut.digest,
        roots=roots,
        members=members,
        digest=canonical_digest(payload),
    )
