from __future__ import annotations

import fcntl
import hashlib
import json
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping


class EventOrdinalError(RuntimeError):
    pass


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
        raise EventOrdinalError("event ordinal state must be finite canonical JSON") from exc


def _digest(value: Any) -> str:
    return hashlib.sha256(_canonical_json(value).encode("utf-8")).hexdigest()


def _nonempty(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise EventOrdinalError(f"{name} must be a nonempty string")
    return value


def _fsync_directory(path: Path) -> None:
    descriptor = os.open(path, os.O_RDONLY | os.O_DIRECTORY)
    try:
        os.fsync(descriptor)
    finally:
        os.close(descriptor)


def _atomic_write_fsynced(path: Path, value: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    with temporary.open("w", encoding="utf-8") as stream:
        stream.write(_canonical_json(value) + "\n")
        stream.flush()
        os.fsync(stream.fileno())
    temporary.replace(path)
    _fsync_directory(path.parent)


@dataclass(frozen=True)
class EventOrdinalClaim:
    run_id: str
    ordinal: int
    trigger_ordinal: int
    event_identity_digest: str
    entry_digest: str
    manifest_digest: str
    event_arrived_at_unix_seconds: float
    event_arrived_at_monotonic_ns: int
    linearized_at_unix_seconds: float
    linearized_at_monotonic_ns: int
    idempotent_replay: bool

    @property
    def is_trigger(self) -> bool:
        return self.ordinal == self.trigger_ordinal

    def to_mapping(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "ordinal": self.ordinal,
            "trigger_ordinal": self.trigger_ordinal,
            "is_trigger": self.is_trigger,
            "event_identity_digest": self.event_identity_digest,
            "entry_digest": self.entry_digest,
            "manifest_digest": self.manifest_digest,
            "event_arrived_at_unix_seconds": self.event_arrived_at_unix_seconds,
            "event_arrived_at_monotonic_ns": self.event_arrived_at_monotonic_ns,
            "linearized_at_unix_seconds": self.linearized_at_unix_seconds,
            "linearized_at_monotonic_ns": self.linearized_at_monotonic_ns,
            "idempotent_replay": self.idempotent_replay,
        }


@dataclass(frozen=True)
class FileEventOrdinalCoordinator:
    """Linearize natural events across proxy processes without a root barrier.

    The exclusive file lock covers only manifest validation and one atomic
    append.  It never waits for another event, CMM state, or controller action.
    A duplicate identity receives its existing row and cannot consume a second
    ordinal.
    """

    run_id: str
    directory: Path
    trigger_ordinal: int
    expected_event_count: int

    def __post_init__(self) -> None:
        _nonempty("run_id", self.run_id)
        if self.trigger_ordinal <= 0:
            raise EventOrdinalError("trigger_ordinal must be positive")
        if self.expected_event_count < self.trigger_ordinal:
            raise EventOrdinalError(
                "expected_event_count must cover the trigger ordinal"
            )

    @property
    def manifest_path(self) -> Path:
        return self.directory / "event-ordinal-manifest.json"

    @property
    def lock_path(self) -> Path:
        return self.directory / "event-ordinal-manifest.lock"

    def _empty_manifest(self) -> dict[str, Any]:
        body = {
            "schema_version": "ame.opencode-global-event-ordinal-manifest.v1",
            "run_id": self.run_id,
            "trigger_ordinal": self.trigger_ordinal,
            "expected_event_count": self.expected_event_count,
            "entries": [],
        }
        return {**body, "manifest_digest": _digest(body)}

    def _load_and_validate(self) -> dict[str, Any]:
        if not self.manifest_path.exists():
            return self._empty_manifest()
        try:
            manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise EventOrdinalError("cannot load event ordinal manifest") from exc
        if not isinstance(manifest, dict):
            raise EventOrdinalError("event ordinal manifest must be an object")
        digest = manifest.get("manifest_digest")
        body = {key: value for key, value in manifest.items() if key != "manifest_digest"}
        if digest != _digest(body):
            raise EventOrdinalError("event ordinal manifest digest mismatch")
        if manifest.get("schema_version") != (
            "ame.opencode-global-event-ordinal-manifest.v1"
        ):
            raise EventOrdinalError("unexpected event ordinal manifest schema")
        if manifest.get("run_id") != self.run_id:
            raise EventOrdinalError("event ordinal run identity changed")
        if int(manifest.get("trigger_ordinal", -1)) != self.trigger_ordinal:
            raise EventOrdinalError("event ordinal trigger changed")
        if int(manifest.get("expected_event_count", -1)) != self.expected_event_count:
            raise EventOrdinalError("expected event count changed")
        entries = manifest.get("entries")
        if not isinstance(entries, list):
            raise EventOrdinalError("event ordinal entries must be a list")
        previous_digest: str | None = None
        identities: set[str] = set()
        for expected_ordinal, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                raise EventOrdinalError("event ordinal entry must be an object")
            entry_digest = entry.get("entry_digest")
            entry_body = {
                key: value for key, value in entry.items() if key != "entry_digest"
            }
            if entry_digest != _digest(entry_body):
                raise EventOrdinalError("event ordinal entry digest mismatch")
            if int(entry.get("ordinal", -1)) != expected_ordinal:
                raise EventOrdinalError("event ordinals are not contiguous")
            if entry.get("previous_entry_digest") != previous_digest:
                raise EventOrdinalError("event ordinal hash chain is broken")
            identity = _nonempty(
                "event_identity_digest", entry.get("event_identity_digest")
            )
            if identity in identities:
                raise EventOrdinalError("duplicate event identity in manifest")
            identities.add(identity)
            previous_digest = str(entry_digest)
        if len(entries) > self.expected_event_count:
            raise EventOrdinalError("manifest exceeds expected event count")
        return manifest

    def validate_manifest(self) -> dict[str, Any]:
        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock_stream:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            try:
                return self._load_and_validate()
            finally:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    def claim(
        self,
        event_identity: Mapping[str, Any],
        *,
        event_arrived_at_unix_seconds: float | None = None,
        event_arrived_at_monotonic_ns: int | None = None,
    ) -> EventOrdinalClaim:
        identity = dict(event_identity)
        event_identity_digest = _digest(identity)
        arrived_unix = (
            time.time()
            if event_arrived_at_unix_seconds is None
            else float(event_arrived_at_unix_seconds)
        )
        arrived_monotonic_ns = (
            time.monotonic_ns()
            if event_arrived_at_monotonic_ns is None
            else int(event_arrived_at_monotonic_ns)
        )
        if arrived_monotonic_ns < 0:
            raise EventOrdinalError("event arrival monotonic time must be nonnegative")

        self.directory.mkdir(parents=True, exist_ok=True)
        with self.lock_path.open("a+b") as lock_stream:
            fcntl.flock(lock_stream.fileno(), fcntl.LOCK_EX)
            try:
                manifest = self._load_and_validate()
                for entry in manifest["entries"]:
                    if entry["event_identity_digest"] == event_identity_digest:
                        return self._claim_from_entry(
                            entry, manifest["manifest_digest"], idempotent=True
                        )
                ordinal = len(manifest["entries"]) + 1
                if ordinal > self.expected_event_count:
                    raise EventOrdinalError("all expected event ordinals are assigned")
                linearized_unix = time.time()
                linearized_monotonic_ns = time.monotonic_ns()
                previous = (
                    manifest["entries"][-1]["entry_digest"]
                    if manifest["entries"]
                    else None
                )
                entry_body = {
                    "ordinal": ordinal,
                    "event_identity": identity,
                    "event_identity_digest": event_identity_digest,
                    "event_arrived_at_unix_seconds": arrived_unix,
                    "event_arrived_at_monotonic_ns": arrived_monotonic_ns,
                    "linearized_at_unix_seconds": linearized_unix,
                    "linearized_at_monotonic_ns": linearized_monotonic_ns,
                    "previous_entry_digest": previous,
                }
                entry = {**entry_body, "entry_digest": _digest(entry_body)}
                new_body = {
                    key: value
                    for key, value in manifest.items()
                    if key != "manifest_digest"
                }
                new_body["entries"] = [*manifest["entries"], entry]
                new_manifest = {
                    **new_body,
                    "manifest_digest": _digest(new_body),
                }
                _atomic_write_fsynced(self.manifest_path, new_manifest)
                return self._claim_from_entry(
                    entry, new_manifest["manifest_digest"], idempotent=False
                )
            finally:
                fcntl.flock(lock_stream.fileno(), fcntl.LOCK_UN)

    def _claim_from_entry(
        self, entry: Mapping[str, Any], manifest_digest: str, *, idempotent: bool
    ) -> EventOrdinalClaim:
        return EventOrdinalClaim(
            run_id=self.run_id,
            ordinal=int(entry["ordinal"]),
            trigger_ordinal=self.trigger_ordinal,
            event_identity_digest=str(entry["event_identity_digest"]),
            entry_digest=str(entry["entry_digest"]),
            manifest_digest=manifest_digest,
            event_arrived_at_unix_seconds=float(
                entry["event_arrived_at_unix_seconds"]
            ),
            event_arrived_at_monotonic_ns=int(
                entry["event_arrived_at_monotonic_ns"]
            ),
            linearized_at_unix_seconds=float(entry["linearized_at_unix_seconds"]),
            linearized_at_monotonic_ns=int(entry["linearized_at_monotonic_ns"]),
            idempotent_replay=idempotent,
        )
