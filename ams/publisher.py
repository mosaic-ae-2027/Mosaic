from __future__ import annotations

import hashlib
import json
import queue
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Protocol, Sequence

from .runtime import ContinuationLeaseCoordinator


class SemanticPublisherError(RuntimeError):
    pass


def build_publisher_config(
    *,
    run_id: str,
    semantic_journal_path: Path,
    generation_beacon_path: Path,
    journal_storage: str = "FULL_HISTORY_V1",
) -> Mapping[str, Any]:
    """Build the small program-facing configuration for AMS publication."""

    if journal_storage not in {"FULL_HISTORY_V1", "APPEND_ONLY_LATEST_V2"}:
        raise SemanticPublisherError(
            f"unsupported semantic journal storage: {journal_storage}"
        )
    result = {
        "schema_version": "ame.opencode-online-semantic-publisher.v1",
        "run_id": run_id,
        "journal_path": str(semantic_journal_path.resolve()),
        "generation_beacon_path": str(generation_beacon_path.resolve()),
        "request_path_behavior": "IN_MEMORY_ENQUEUE_ONLY",
        "pending_snapshot_policy": "COALESCE_TO_NEWEST_GENERATION",
        "waits_for_cmm": False,
        "waits_for_controller": False,
        "uses_task_outcome": False,
        "actuation": None,
    }
    if journal_storage != "FULL_HISTORY_V1":
        result["journal_storage"] = journal_storage
    return result


class SemanticEpochSink(Protocol):
    def publish(
        self,
        *,
        semantic_generation: int,
        event_id: str,
        event_kind: str,
        resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]],
        proxy_active_requests: Sequence[Mapping[str, Any]],
    ) -> Any: ...


def _digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


@dataclass
class SemanticSnapshotPublisher:
    """Move semantic snapshot persistence off the serving request path.

    ``publish_transition`` takes one coordinator snapshot and performs a
    nonblocking in-memory enqueue.  A single worker serializes snapshots into
    the durable sink.  It never calls a CMM, allocator, arm selector, or action
    executor.  Generation coalescing is intentional: the controller needs the
    newest complete state, not a prediction for every program instruction.
    Pending snapshots are coalesced to the newest generation if persistence
    falls behind request arrivals.
    """

    coordinator: ContinuationLeaseCoordinator
    sink: SemanticEpochSink
    _queue: queue.Queue[dict[str, Any] | None] = field(
        default_factory=queue.Queue, init=False, repr=False
    )
    _enqueue_lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )
    _last_enqueued_generation: int = field(default=-1, init=False)
    _last_persisted_generation: int = field(default=-1, init=False)
    _worker_error: BaseException | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False)
    _worker: threading.Thread = field(init=False, repr=False)
    generation_beacon: Any | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        self._worker = threading.Thread(
            target=self._run,
            name="ams-semantic-publisher",
            daemon=True,
        )
        self._worker.start()
        if self.generation_beacon is not None:
            self.coordinator.set_generation_listener(
                self.generation_beacon.write
            )

    @classmethod
    def from_config_file(
        cls,
        coordinator: ContinuationLeaseCoordinator | None,
        config_path: str | Path | None,
    ) -> "SemanticSnapshotPublisher | None":
        if config_path is None or not str(config_path).strip():
            return None
        if coordinator is None:
            raise SemanticPublisherError(
                "online semantic publication requires continuation-scoped sessions"
            )
        path = Path(config_path).resolve()
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise SemanticPublisherError(
                f"cannot read online semantic publisher config: {path}"
            ) from exc
        if config.get("schema_version") != (
            "ame.opencode-online-semantic-publisher.v1"
        ):
            raise SemanticPublisherError(
                "unexpected online semantic publisher schema"
            )
        run_id = config.get("run_id")
        journal_path = config.get("journal_path")
        beacon_path = config.get("generation_beacon_path")
        if not isinstance(run_id, str) or not run_id.strip():
            raise SemanticPublisherError("publisher run_id must be nonempty")
        if not isinstance(journal_path, str) or not journal_path.strip():
            raise SemanticPublisherError(
                "publisher journal_path must be nonempty"
            )
        if not isinstance(beacon_path, str) or not beacon_path.strip():
            raise SemanticPublisherError(
                "publisher generation_beacon_path must be nonempty"
            )
        # The agent runtime depends only on AMS persistence contracts. It does
        # not import a GMM policy or a CMM implementation.
        try:
            from ams.journal import (
                AppendOnlyOnlineSemanticEpochJournal,
                FileOnlineSemanticEpochJournal,
            )
            from ams.beacon import (
                SemanticGenerationBeaconWriter,
            )
        except ImportError as exc:
            raise SemanticPublisherError(
                "AMS runtime package is required for online publication"
            ) from exc
        storage = str(config.get("journal_storage") or "FULL_HISTORY_V1")
        if storage == "FULL_HISTORY_V1":
            sink = FileOnlineSemanticEpochJournal(
                Path(journal_path).resolve(), run_id=run_id
            )
        elif storage == "APPEND_ONLY_LATEST_V2":
            sink = AppendOnlyOnlineSemanticEpochJournal(
                Path(journal_path).resolve(), run_id=run_id
            )
        else:
            raise SemanticPublisherError(
                f"unsupported online semantic journal storage: {storage}"
            )
        beacon = SemanticGenerationBeaconWriter(Path(beacon_path).resolve())
        return cls(coordinator, sink, generation_beacon=beacon)

    @staticmethod
    def _compile_snapshot(snapshot: Mapping[str, Any]) -> tuple[dict, list]:
        leases = snapshot.get("active_lease_table") or []
        incomplete = [
            row
            for row in leases
            if not isinstance(row.get("backend_session_id"), str)
            or not row["backend_session_id"].strip()
        ]
        if incomplete:
            raise SemanticPublisherError(
                "semantic snapshot contains an open, unbound CMM reservation"
            )
        bindings: dict[str, list[dict[str, Any]]] = {}
        for row in leases:
            component = str(row["component_id"])
            bindings.setdefault(component, []).append(
                {
                    "root_id": str(row["root_id"]),
                    "application_continuation_id": str(row["application_id"]),
                    "backend_session_id": str(row["backend_session_id"]),
                    "application_role": row.get("application_role"),
                    "parent_application_continuation_id": row.get(
                        "parent_application_id"
                    ),
                    "materialized_request_count": int(
                        row.get("materialized_request_count", 0)
                    ),
                    "inflight_request_count": int(
                        row.get("inflight_request_count", 0)
                    ),
                    "last_completed_context_tokens": int(
                        row.get("last_completed_context_tokens", 0)
                    ),
                    "next_request_obligation": str(
                        row.get("next_request_obligation", "MAY_RESUME")
                    ),
                    **(
                        {
                            "returned_from_component_ids": sorted(
                                str(component)
                                for component in row[
                                    "returned_from_component_ids"
                                ]
                            )
                        }
                        if row.get("returned_from_component_ids")
                        else {}
                    ),
                }
            )
        bindings = {
            component: sorted(
                rows,
                key=lambda item: (
                    item["root_id"], item["application_continuation_id"]
                ),
            )
            for component, rows in sorted(bindings.items())
        }
        active = [dict(row) for row in snapshot.get("proxy_active_requests") or []]
        return bindings, active

    def publish_transition(
        self, *, event_kind: str, source_identity: Mapping[str, Any]
    ) -> Mapping[str, Any]:
        started_ns = time.monotonic_ns()
        if not isinstance(event_kind, str) or not event_kind.strip():
            raise SemanticPublisherError("event_kind must be nonempty")
        if not isinstance(source_identity, Mapping) or not source_identity:
            raise SemanticPublisherError("source_identity must be nonempty")
        with self._enqueue_lock:
            if self._closed:
                raise SemanticPublisherError("semantic publisher is closed")
            if self._worker_error is not None:
                raise SemanticPublisherError(
                    f"semantic publisher worker failed: {self._worker_error}"
                )
            snapshot = self.coordinator.online_snapshot()
            generation = int(snapshot["semantic_generation"])
            if generation <= self._last_enqueued_generation:
                return {
                    "status": "SUPERSEDED_GENERATION",
                    "semantic_generation": generation,
                    "enqueue_elapsed_ns": time.monotonic_ns() - started_ns,
                    "waited_for_cmm": False,
                    "waited_for_controller": False,
                    "actuation": None,
                }
            try:
                bindings, active = self._compile_snapshot(snapshot)
            except SemanticPublisherError:
                return {
                    "status": "INCOMPLETE_OPEN_RESERVATION",
                    "semantic_generation": generation,
                    "enqueue_elapsed_ns": time.monotonic_ns() - started_ns,
                    "waited_for_cmm": False,
                    "waited_for_controller": False,
                    "actuation": None,
                }
            identity = {
                "semantic_generation": generation,
                "source_identity": dict(source_identity),
                "snapshot_digest": _digest(
                    {
                        "resource_scope_bindings": bindings,
                        "proxy_active_requests": active,
                    }
                ),
            }
            event_id = f"ame-semantic-{_digest(identity)}"
            coalesced = 0
            while True:
                try:
                    pending = self._queue.get_nowait()
                except queue.Empty:
                    break
                if pending is None:
                    self._queue.task_done()
                    raise SemanticPublisherError(
                        "semantic publisher is closing"
                    )
                coalesced += 1
                self._queue.task_done()
            self._queue.put_nowait(
                {
                    "semantic_generation": generation,
                    "event_id": event_id,
                    "event_kind": event_kind,
                    "resource_scope_bindings": bindings,
                    "proxy_active_requests": active,
                }
            )
            self._last_enqueued_generation = generation
            return {
                "status": "ENQUEUED",
                "semantic_generation": generation,
                "event_id": event_id,
                "coalesced_pending_snapshot_count": coalesced,
                "enqueue_elapsed_ns": time.monotonic_ns() - started_ns,
                "waited_for_cmm": False,
                "waited_for_controller": False,
                "actuation": None,
            }

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                if self._worker_error is not None:
                    continue
                generation = int(item["semantic_generation"])
                if generation <= self._last_persisted_generation:
                    continue
                self.sink.publish(**item)
                self._last_persisted_generation = generation
            except BaseException as exc:  # surfaced by assert_healthy/next publish
                self._worker_error = exc
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        self._queue.join()
        self.assert_healthy()

    def assert_healthy(self) -> None:
        if self._worker_error is not None:
            raise SemanticPublisherError(
                f"semantic publisher worker failed: {self._worker_error}"
            ) from self._worker_error

    def close(self) -> None:
        with self._enqueue_lock:
            if self._closed:
                self.assert_healthy()
                return
            self._closed = True
            self._queue.put_nowait(None)
        self._queue.join()
        self._worker.join(timeout=5)
        if self._worker.is_alive():
            raise SemanticPublisherError("semantic publisher did not stop")
        if self.generation_beacon is not None:
            self.coordinator.set_generation_listener(None)
            self.generation_beacon.close()
        self.assert_healthy()
