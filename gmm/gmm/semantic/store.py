"""Deterministic in-memory event store for AME semantic cuts."""

from __future__ import annotations

from dataclasses import dataclass, field
from threading import RLock
from typing import Dict, Iterable, Optional

from .types import (
    ContinuationSnapshot,
    EffectNode,
    RequestContext,
    RootSnapshot,
    SemanticCut,
    SemanticError,
    SemanticEvent,
    SemanticEventKind,
)


@dataclass
class _MutableRoot:
    problem_id: str
    root_id: str
    semantic_epoch: int
    root_weight: float
    effect: Optional[EffectNode] = None
    continuations: Dict[str, ContinuationSnapshot] = field(default_factory=dict)


class SemanticCutStore:
    """Apply ordered logical events and capture immutable semantic cuts.

    The store is deliberately independent of GMM connectors and memory control.
    A single global event sequence makes a replay deterministic.  Semantic
    epochs may stay equal across events within one logical cut but never move
    backwards for a root.
    """

    def __init__(self) -> None:
        self._roots: Dict[str, _MutableRoot] = {}
        self._closed_roots = set()  # type: set[str]
        self._event_ids = set()  # type: set[str]
        self._event_high_watermark = 0
        self._lock = RLock()

    @property
    def event_high_watermark(self) -> int:
        with self._lock:
            return self._event_high_watermark

    @property
    def open_root_count(self) -> int:
        with self._lock:
            return len(self._roots)

    def ingest(self, event: SemanticEvent) -> None:
        with self._lock:
            if event.event_id in self._event_ids:
                raise SemanticError("duplicate semantic event_id: %s" % event.event_id)
            if event.sequence != self._event_high_watermark + 1:
                raise SemanticError(
                    "event sequence gap: expected %d, received %d"
                    % (self._event_high_watermark + 1, event.sequence)
                )
            context = event.context
            root = self._roots.get(context.root_id)
            if event.kind is SemanticEventKind.ROOT_OPEN:
                if root is not None or context.root_id in self._closed_roots:
                    raise SemanticError("root already exists or is closed: %s" % context.root_id)
                root = _MutableRoot(
                    problem_id=context.problem_id,
                    root_id=context.root_id,
                    semantic_epoch=context.semantic_epoch,
                    root_weight=float(context.root_weight),
                )
                self._roots[context.root_id] = root
            else:
                if root is None:
                    raise SemanticError("event references unopened root: %s" % context.root_id)
                self._validate_context(root, context)
                root.semantic_epoch = context.semantic_epoch
                if event.kind is SemanticEventKind.CONTINUATION_STATE:
                    assert event.continuation_state is not None
                    root.continuations[context.continuation_id] = ContinuationSnapshot(
                        context=context, state=event.continuation_state
                    )
                elif event.kind is SemanticEventKind.ROOT_EFFECT:
                    assert event.effect is not None
                    root.effect = event.effect
                elif event.kind is SemanticEventKind.ROOT_CLOSE:
                    del self._roots[context.root_id]
                    self._closed_roots.add(context.root_id)
            self._event_ids.add(event.event_id)
            self._event_high_watermark = event.sequence

    def ingest_many(self, events: Iterable[SemanticEvent]) -> None:
        for event in events:
            self.ingest(event)

    @staticmethod
    def _validate_context(root: _MutableRoot, context: RequestContext) -> None:
        if root.problem_id != context.problem_id:
            raise SemanticError("problem_id changed within root")
        if context.semantic_epoch < root.semantic_epoch:
            raise SemanticError("semantic_epoch moved backwards")
        if float(context.root_weight) != root.root_weight:
            raise SemanticError("root_weight changed after ROOT_OPEN")

    def capture_cut(
        self, cut_id: str, root_ids: Optional[Iterable[str]] = None
    ) -> SemanticCut:
        with self._lock:
            selected = (
                sorted(self._roots)
                if root_ids is None
                else sorted({str(root_id) for root_id in root_ids})
            )
            snapshots = []
            for root_id in selected:
                root = self._roots.get(root_id)
                if root is None:
                    raise SemanticError("cannot capture unopened root: %s" % root_id)
                if root.effect is None:
                    raise SemanticError("root has no materialized effect: %s" % root_id)
                snapshots.append(
                    RootSnapshot(
                        problem_id=root.problem_id,
                        root_id=root.root_id,
                        semantic_epoch=root.semantic_epoch,
                        root_weight=root.root_weight,
                        effect=root.effect,
                        continuations=tuple(
                            root.continuations[key]
                            for key in sorted(root.continuations)
                        ),
                    )
                )
            return SemanticCut.create(
                cut_id=cut_id,
                event_high_watermark=self._event_high_watermark,
                roots=snapshots,
            )
