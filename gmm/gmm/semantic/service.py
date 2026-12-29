"""Append-only service boundary for the read-only AME M0 semantic core."""

from __future__ import annotations

import json
from pathlib import Path
from threading import RLock
from typing import Dict, Iterable, Optional, TextIO, Tuple

from .compiler import CompiledCut, compile_cut
from .store import SemanticCutStore
from .types import SemanticError, SemanticEvent, SemanticEventDraft, canonical_digest


class SemanticTraceWriter:
    """Write validated semantic records as flushed, append-only JSONL."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path).expanduser().resolve()
        self._file: Optional[TextIO] = None
        self._record_sequence = 0
        self._lock = RLock()

    def write(self, record_type: str, payload: object) -> None:
        with self._lock:
            if self._file is None:
                self.path.parent.mkdir(parents=True, exist_ok=True)
                self._file = self.path.open("a", encoding="utf-8")
            self._record_sequence += 1
            record = {
                "schema_version": "ame.semantic-trace-record.v1",
                "record_sequence": self._record_sequence,
                "record_type": str(record_type),
                "payload_digest": canonical_digest(payload),
                "payload": payload,
            }
            self._file.write(
                json.dumps(
                    record,
                    sort_keys=True,
                    separators=(",", ":"),
                    ensure_ascii=False,
                    allow_nan=False,
                )
                + "\n"
            )
            self._file.flush()

    def close(self) -> None:
        with self._lock:
            if self._file is not None:
                self._file.close()
                self._file = None


class SemanticCoreService:
    """Own logical state, compile cuts, and optionally log them.

    The constructor intentionally accepts neither a component registry nor a
    budget callback.  This makes M0 non-actuating by construction.
    """

    def __init__(
        self,
        *,
        store: Optional[SemanticCutStore] = None,
        trace_path: Optional[Path] = None,
    ) -> None:
        self._store = store or SemanticCutStore()
        self._writer = (
            None if trace_path is None else SemanticTraceWriter(trace_path)
        )
        self._ingress_lock = RLock()
        self._producer_high_watermarks: Dict[str, int] = {}
        self._draft_receipts: Dict[str, Tuple[str, SemanticEvent]] = {}

    @property
    def store(self) -> SemanticCutStore:
        return self._store

    def ingest(self, event: SemanticEvent) -> None:
        with self._ingress_lock:
            self._store.ingest(event)
            if self._writer is not None:
                self._writer.write("EVENT", event.to_mapping())

    def ingest_many(self, events: Iterable[SemanticEvent]) -> None:
        for event in events:
            self.ingest(event)

    def submit(self, draft: SemanticEventDraft) -> SemanticEvent:
        """Idempotently admit one producer-local draft and assign global order."""

        with self._ingress_lock:
            draft_mapping = draft.to_mapping()
            draft_digest = canonical_digest(draft_mapping)
            receipt = self._draft_receipts.get(draft.event_id)
            if receipt is not None:
                prior_digest, prior_event = receipt
                if prior_digest != draft_digest:
                    raise SemanticError(
                        "conflicting retry for semantic event_id: %s" % draft.event_id
                    )
                return prior_event
            expected = self._producer_high_watermarks.get(draft.producer_id, 0) + 1
            if draft.producer_sequence != expected:
                raise SemanticError(
                    "producer sequence gap for %s: expected %d, received %d"
                    % (draft.producer_id, expected, draft.producer_sequence)
                )
            event = draft.to_event(self._store.event_high_watermark + 1)
            self._store.ingest(event)
            self._producer_high_watermarks[draft.producer_id] = draft.producer_sequence
            self._draft_receipts[draft.event_id] = (draft_digest, event)
            if self._writer is not None:
                self._writer.write(
                    "EVENT",
                    {
                        **event.to_mapping(),
                        "producer_id": draft.producer_id,
                        "producer_sequence": draft.producer_sequence,
                        "draft_digest": draft_digest,
                    },
                )
            return event

    def capture_and_compile(
        self,
        cut_id: str,
        root_ids: Optional[Iterable[str]] = None,
    ) -> CompiledCut:
        with self._ingress_lock:
            cut = self._store.capture_cut(cut_id, root_ids)
            compiled = compile_cut(cut)
            if self._writer is not None:
                self._writer.write(
                    "CUT",
                    {
                        "semantic_cut": cut.to_mapping(),
                        "compiled_cut": compiled.to_mapping(),
                    },
                )
            return compiled

    def close(self) -> None:
        if self._writer is not None:
            self._writer.close()

    def __enter__(self) -> "SemanticCoreService":
        return self

    def __exit__(self, exc_type: object, exc_value: object, traceback: object) -> bool:
        self.close()
        return False
