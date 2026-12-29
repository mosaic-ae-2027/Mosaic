"""Immutable public types for the read-only AME M0 boundary."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple


class SemanticError(ValueError):
    """Raised when an AME event or effect violates semantic invariants."""


class EffectOp(str, Enum):
    STAGE = "stage"
    FIXED = "fixed"
    SEQ = "seq"
    ALL = "all"
    ANY = "any"


class ValueStatus(str, Enum):
    EXACT = "EXACT"
    DISTRIBUTION = "DISTRIBUTION"
    UNKNOWN = "UNKNOWN"


class ContinuationState(str, Enum):
    READY = "READY"
    RUNNING = "RUNNING"
    SUSPENDED_LIVE = "SUSPENDED_LIVE"
    CANCEL_PENDING = "CANCEL_PENDING"
    DEAD = "DEAD"

    @property
    def protects_state(self) -> bool:
        return self is not ContinuationState.DEAD


class SemanticEventKind(str, Enum):
    ROOT_OPEN = "ROOT_OPEN"
    CONTINUATION_STATE = "CONTINUATION_STATE"
    ROOT_EFFECT = "ROOT_EFFECT"
    ROOT_CLOSE = "ROOT_CLOSE"


def _canonical_json(value: Any) -> str:
    try:
        return json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        )
    except (TypeError, ValueError) as exc:
        raise SemanticError("semantic payload must be finite canonical JSON") from exc


def canonical_digest(value: Any) -> str:
    """Return the stable SHA-256 digest used by events, effects, and cuts."""

    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _require_id(name: str, value: str) -> None:
    if not isinstance(value, str) or not value.strip():
        raise SemanticError("%s must be a nonempty string" % name)


def _value_status(raw: Any, fallback: ValueStatus) -> ValueStatus:
    if raw is None:
        return fallback
    text = str(raw).strip().upper()
    if text in {item.value for item in ValueStatus}:
        return ValueStatus(text)
    if "LATENT" in text or "DISTRIBUT" in text:
        return ValueStatus.DISTRIBUTION
    if "UNKNOWN" in text:
        return ValueStatus.UNKNOWN
    if "EXACT" in text or "MATERIAL" in text or "REALIZED" in text:
        return ValueStatus.EXACT
    raise SemanticError("unsupported value_status: %s" % raw)


@dataclass(frozen=True)
class RequestContext:
    """Causal identity propagated with one agent continuation.

    The context contains program identity only.  It deliberately carries no
    component budget, GPU pointer, cache page, or allocator command.
    """

    problem_id: str
    root_id: str
    continuation_id: str
    semantic_epoch: int
    parent_continuation_id: Optional[str] = None
    join_path: Tuple[str, ...] = ()
    root_weight: float = 1.0
    trace_id: Optional[str] = None

    def __post_init__(self) -> None:
        _require_id("problem_id", self.problem_id)
        _require_id("root_id", self.root_id)
        _require_id("continuation_id", self.continuation_id)
        if self.parent_continuation_id is not None:
            _require_id("parent_continuation_id", self.parent_continuation_id)
        if self.trace_id is not None:
            _require_id("trace_id", self.trace_id)
        if not isinstance(self.semantic_epoch, int) or self.semantic_epoch < 0:
            raise SemanticError("semantic_epoch must be a nonnegative integer")
        if not math.isfinite(float(self.root_weight)) or self.root_weight <= 0:
            raise SemanticError("root_weight must be finite and positive")
        for member in self.join_path:
            _require_id("join_path member", member)

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "root_id": self.root_id,
            "continuation_id": self.continuation_id,
            "semantic_epoch": self.semantic_epoch,
            "parent_continuation_id": self.parent_continuation_id,
            "join_path": list(self.join_path),
            "root_weight": float(self.root_weight),
            "trace_id": self.trace_id,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "RequestContext":
        return cls(
            problem_id=str(value["problem_id"]),
            root_id=str(value["root_id"]),
            continuation_id=str(value["continuation_id"]),
            semantic_epoch=int(value["semantic_epoch"]),
            parent_continuation_id=(
                None
                if value.get("parent_continuation_id") is None
                else str(value["parent_continuation_id"])
            ),
            join_path=tuple(str(item) for item in value.get("join_path", [])),
            root_weight=float(value.get("root_weight", 1.0)),
            trace_id=(
                None if value.get("trace_id") is None else str(value["trace_id"])
            ),
        )


@dataclass(frozen=True)
class EffectNode:
    """One immutable recursive effect node with lossless source round-tripping."""

    op: EffectOp
    node_id: str
    children: Tuple["EffectNode", ...] = ()
    component_class: Optional[str] = None
    operation_class: Optional[str] = None
    continuation_id: Optional[str] = None
    effect_instance_id: Optional[str] = None
    value_status: ValueStatus = ValueStatus.EXACT
    materialized: bool = True
    horizon_admitted: bool = False
    fixed_duration_ms: float = 0.0
    _source_json: str = field(default="{}", repr=False, compare=False)

    @classmethod
    def from_mapping(
        cls,
        value: Mapping[str, Any],
        *,
        default_value_status: ValueStatus = ValueStatus.EXACT,
        default_materialized: bool = True,
        _path: Tuple[int, ...] = (),
    ) -> "EffectNode":
        if not isinstance(value, Mapping):
            raise SemanticError("effect node must be a mapping")
        raw = json.loads(_canonical_json(value))
        try:
            op = EffectOp(str(raw.get("op", "")).lower())
        except ValueError as exc:
            raise SemanticError("unsupported effect op: %s" % raw.get("op")) from exc
        node_id = str(raw.get("node_id") or ".".join(map(str, _path)) or "root")
        _require_id("node_id", node_id)
        status = _value_status(raw.get("value_status"), default_value_status)
        materialized = bool(raw.get("materialized", default_materialized))
        horizon_admitted = bool(raw.get("horizon_admitted", False))
        if horizon_admitted and materialized:
            raise SemanticError(
                "horizon_admitted is only meaningful for an unmaterialized factor"
            )
        if horizon_admitted and status is not ValueStatus.DISTRIBUTION:
            raise SemanticError(
                "horizon_admitted factor must have DISTRIBUTION value status"
            )
        raw_children = raw.get("children", [])
        if op in {EffectOp.SEQ, EffectOp.ALL, EffectOp.ANY}:
            if not isinstance(raw_children, list):
                raise SemanticError("%s effect requires a children list" % op.value)
            if op in {EffectOp.ALL, EffectOp.ANY} and not raw_children:
                raise SemanticError("%s effect requires at least one child" % op.value)
            children = tuple(
                cls.from_mapping(
                    child,
                    default_value_status=status,
                    default_materialized=materialized,
                    _path=(*_path, index),
                )
                for index, child in enumerate(raw_children)
            )
        else:
            if raw_children:
                raise SemanticError("leaf effect cannot have children")
            children = ()
        if op is EffectOp.STAGE:
            component = raw.get("component_class")
            operation = raw.get("operation_class") or raw.get("stage_id")
            if component is None and operation is None:
                raise SemanticError("stage effect requires component_class or stage_id")
        else:
            component = raw.get("component_class")
            operation = raw.get("operation_class")
        fixed_duration = float(raw.get("fixed_duration_ms", 0.0))
        if op is EffectOp.FIXED and (
            not math.isfinite(fixed_duration) or fixed_duration < 0
        ):
            raise SemanticError("fixed_duration_ms must be finite and nonnegative")
        continuation_id = raw.get("continuation_id")
        effect_instance_id = raw.get("effect_instance_id")
        if continuation_id is not None:
            _require_id("continuation_id", str(continuation_id))
        if effect_instance_id is not None:
            _require_id("effect_instance_id", str(effect_instance_id))
        return cls(
            op=op,
            node_id=node_id,
            children=children,
            component_class=None if component is None else str(component),
            operation_class=None if operation is None else str(operation),
            continuation_id=(
                None if continuation_id is None else str(continuation_id)
            ),
            effect_instance_id=(
                None if effect_instance_id is None else str(effect_instance_id)
            ),
            value_status=status,
            materialized=materialized,
            horizon_admitted=horizon_admitted,
            fixed_duration_ms=fixed_duration,
            _source_json=_canonical_json(raw),
        )

    @property
    def source_digest(self) -> str:
        return hashlib.sha256(self._source_json.encode("utf-8")).hexdigest()

    def to_mapping(self) -> Dict[str, Any]:
        return json.loads(self._source_json)

    def semantic_mapping(self) -> Dict[str, Any]:
        """Return normalized fields that determine compiler behavior."""

        semantics = {
            "op": self.op.value,
            "node_id": self.node_id,
            "children": [child.semantic_mapping() for child in self.children],
            "component_class": self.component_class,
            "operation_class": self.operation_class,
            "continuation_id": self.continuation_id,
            "effect_instance_id": self.effect_instance_id,
            "value_status": self.value_status.value,
            "materialized": self.materialized,
            "fixed_duration_ms": self.fixed_duration_ms,
            "source_digest": self.source_digest,
        }
        # Preserve byte-compatible v1 semantics for the default case. Absence
        # means no response authority; only an explicit true opts a forecast in.
        if self.horizon_admitted:
            semantics["horizon_admitted"] = True
        return semantics


@dataclass(frozen=True)
class ContinuationSnapshot:
    context: RequestContext
    state: ContinuationState

    def to_mapping(self) -> Dict[str, Any]:
        return {"context": self.context.to_mapping(), "state": self.state.value}


@dataclass(frozen=True)
class RootSnapshot:
    problem_id: str
    root_id: str
    semantic_epoch: int
    root_weight: float
    effect: EffectNode
    continuations: Tuple[ContinuationSnapshot, ...]

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "problem_id": self.problem_id,
            "root_id": self.root_id,
            "semantic_epoch": self.semantic_epoch,
            "root_weight": self.root_weight,
            "effect": self.effect.semantic_mapping(),
            "effect_source": self.effect.to_mapping(),
            "continuations": [item.to_mapping() for item in self.continuations],
        }


@dataclass(frozen=True)
class SemanticCut:
    schema_version: str
    cut_id: str
    event_high_watermark: int
    roots: Tuple[RootSnapshot, ...]
    digest: str

    @classmethod
    def create(
        cls,
        *,
        cut_id: str,
        event_high_watermark: int,
        roots: Sequence[RootSnapshot],
    ) -> "SemanticCut":
        _require_id("cut_id", cut_id)
        ordered = tuple(sorted(roots, key=lambda item: item.root_id))
        payload = {
            "schema_version": "ame.semantic-cut.v1",
            "cut_id": cut_id,
            "event_high_watermark": int(event_high_watermark),
            "roots": [root.to_mapping() for root in ordered],
        }
        return cls(
            schema_version=payload["schema_version"],
            cut_id=cut_id,
            event_high_watermark=int(event_high_watermark),
            roots=ordered,
            digest=canonical_digest(payload),
        )

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "cut_id": self.cut_id,
            "event_high_watermark": self.event_high_watermark,
            "roots": [root.to_mapping() for root in self.roots],
            "digest": self.digest,
        }


@dataclass(frozen=True)
class SemanticEvent:
    """One ordered mutation of logical agent state.

    Only `ROOT_EFFECT` carries an effect and only `CONTINUATION_STATE` carries a
    continuation state.  Factories make invalid combinations hard to create;
    the store validates them again at ingestion.
    """

    event_id: str
    sequence: int
    kind: SemanticEventKind
    context: RequestContext
    continuation_state: Optional[ContinuationState] = None
    effect: Optional[EffectNode] = None

    def __post_init__(self) -> None:
        _require_id("event_id", self.event_id)
        if not isinstance(self.sequence, int) or self.sequence <= 0:
            raise SemanticError("event sequence must be a positive integer")
        if self.kind is SemanticEventKind.CONTINUATION_STATE:
            if self.continuation_state is None or self.effect is not None:
                raise SemanticError("CONTINUATION_STATE requires only state")
        elif self.kind is SemanticEventKind.ROOT_EFFECT:
            if self.effect is None or self.continuation_state is not None:
                raise SemanticError("ROOT_EFFECT requires only effect")
        elif self.continuation_state is not None or self.effect is not None:
            raise SemanticError("root lifecycle events carry no state/effect")

    @classmethod
    def root_open(
        cls, event_id: str, sequence: int, context: RequestContext
    ) -> "SemanticEvent":
        return cls(event_id, sequence, SemanticEventKind.ROOT_OPEN, context)

    @classmethod
    def continuation_state_change(
        cls,
        event_id: str,
        sequence: int,
        context: RequestContext,
        state: ContinuationState,
    ) -> "SemanticEvent":
        return cls(
            event_id,
            sequence,
            SemanticEventKind.CONTINUATION_STATE,
            context,
            continuation_state=state,
        )

    @classmethod
    def root_effect(
        cls,
        event_id: str,
        sequence: int,
        context: RequestContext,
        effect: EffectNode,
    ) -> "SemanticEvent":
        return cls(
            event_id,
            sequence,
            SemanticEventKind.ROOT_EFFECT,
            context,
            effect=effect,
        )

    @classmethod
    def root_close(
        cls, event_id: str, sequence: int, context: RequestContext
    ) -> "SemanticEvent":
        return cls(event_id, sequence, SemanticEventKind.ROOT_CLOSE, context)

    def to_mapping(self) -> Dict[str, Any]:
        return {
            "schema_version": "ame.semantic-event.v1",
            "event_id": self.event_id,
            "sequence": self.sequence,
            "kind": self.kind.value,
            "context": self.context.to_mapping(),
            "continuation_state": (
                None if self.continuation_state is None else self.continuation_state.value
            ),
            "effect": None if self.effect is None else self.effect.semantic_mapping(),
            "effect_source": (
                None if self.effect is None else self.effect.to_mapping()
            ),
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SemanticEvent":
        if value.get("schema_version") != "ame.semantic-event.v1":
            raise SemanticError("unexpected semantic event schema")
        kind = SemanticEventKind(str(value["kind"]))
        context = RequestContext.from_mapping(value["context"])
        state = value.get("continuation_state")
        semantic_effect = value.get("effect")
        source_effect = value.get("effect_source")
        effect = None
        if source_effect is not None:
            if not isinstance(semantic_effect, Mapping):
                raise SemanticError("effect source is missing normalized semantics")
            # v1 traces written before horizon admission existed implicitly
            # mean that no forecast-only factor had response authority.
            effect = EffectNode.from_mapping(
                source_effect,
                default_value_status=ValueStatus(
                    str(semantic_effect["value_status"])
                ),
                default_materialized=bool(semantic_effect["materialized"]),
            )
            if effect.semantic_mapping() != semantic_effect:
                raise SemanticError("effect source and normalized semantics disagree")
        return cls(
            event_id=str(value["event_id"]),
            sequence=int(value["sequence"]),
            kind=kind,
            context=context,
            continuation_state=(
                None if state is None else ContinuationState(str(state))
            ),
            effect=effect,
        )


@dataclass(frozen=True)
class SemanticEventDraft:
    """Producer-local event submitted to a central M0 ingress.

    Producers own only a contiguous local sequence.  The central semantic
    service deduplicates drafts and assigns the global `SemanticEvent.sequence`.
    """

    event_id: str
    producer_id: str
    producer_sequence: int
    kind: SemanticEventKind
    context: RequestContext
    continuation_state: Optional[ContinuationState] = None
    effect: Optional[EffectNode] = None

    def __post_init__(self) -> None:
        _require_id("event_id", self.event_id)
        _require_id("producer_id", self.producer_id)
        if not isinstance(self.producer_sequence, int) or self.producer_sequence <= 0:
            raise SemanticError("producer_sequence must be a positive integer")
        # Reuse the canonical event's kind/payload validation with a dummy
        # positive sequence; no state is mutated here.
        SemanticEvent(
            event_id=self.event_id,
            sequence=1,
            kind=self.kind,
            context=self.context,
            continuation_state=self.continuation_state,
            effect=self.effect,
        )

    @classmethod
    def root_open(
        cls,
        event_id: str,
        producer_id: str,
        producer_sequence: int,
        context: RequestContext,
    ) -> "SemanticEventDraft":
        return cls(
            event_id,
            producer_id,
            producer_sequence,
            SemanticEventKind.ROOT_OPEN,
            context,
        )

    @classmethod
    def continuation_state_change(
        cls,
        event_id: str,
        producer_id: str,
        producer_sequence: int,
        context: RequestContext,
        state: ContinuationState,
    ) -> "SemanticEventDraft":
        return cls(
            event_id,
            producer_id,
            producer_sequence,
            SemanticEventKind.CONTINUATION_STATE,
            context,
            continuation_state=state,
        )

    @classmethod
    def root_effect(
        cls,
        event_id: str,
        producer_id: str,
        producer_sequence: int,
        context: RequestContext,
        effect: EffectNode,
    ) -> "SemanticEventDraft":
        return cls(
            event_id,
            producer_id,
            producer_sequence,
            SemanticEventKind.ROOT_EFFECT,
            context,
            effect=effect,
        )

    @classmethod
    def root_close(
        cls,
        event_id: str,
        producer_id: str,
        producer_sequence: int,
        context: RequestContext,
    ) -> "SemanticEventDraft":
        return cls(
            event_id,
            producer_id,
            producer_sequence,
            SemanticEventKind.ROOT_CLOSE,
            context,
        )

    def to_event(self, global_sequence: int) -> SemanticEvent:
        return SemanticEvent(
            event_id=self.event_id,
            sequence=global_sequence,
            kind=self.kind,
            context=self.context,
            continuation_state=self.continuation_state,
            effect=self.effect,
        )

    def to_mapping(self) -> Dict[str, Any]:
        event = self.to_event(1).to_mapping()
        event.pop("sequence")
        return {
            **event,
            "schema_version": "ame.semantic-event-draft.v1",
            "producer_id": self.producer_id,
            "producer_sequence": self.producer_sequence,
        }

    @classmethod
    def from_mapping(cls, value: Mapping[str, Any]) -> "SemanticEventDraft":
        if value.get("schema_version") != "ame.semantic-event-draft.v1":
            raise SemanticError("unexpected semantic event draft schema")
        event_value = dict(value)
        event_value["schema_version"] = "ame.semantic-event.v1"
        event_value["sequence"] = 1
        event_value.pop("producer_id", None)
        event_value.pop("producer_sequence", None)
        event = SemanticEvent.from_mapping(event_value)
        return cls(
            event_id=event.event_id,
            producer_id=str(value["producer_id"]),
            producer_sequence=int(value["producer_sequence"]),
            kind=event.kind,
            context=event.context,
            continuation_state=event.continuation_state,
            effect=event.effect,
        )
