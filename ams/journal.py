"""Nonblocking publication of process-global AMS semantic epochs.

The serving request path publishes only an immutable semantic snapshot.  It
never waits for a CMM state stamp, an allocator, an arm reveal, or an action.
The background controller later uses the journal sequence as a semantic
seqlock: an OS/CMM/OS observation is eligible only if the latest sequence is
unchanged across the observation window.

The file-backed transport provides an auditable hash chain without coupling
the program hook path to a GMM or CMM implementation.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import math
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence


JOURNAL_SCHEMA = "ame.online-semantic-epoch-journal.v1"
ENTRY_SCHEMA = "ame.online-semantic-epoch.v1"
APPEND_LATEST_SCHEMA = "ame.online-semantic-epoch-latest.v2"


class OnlineSemanticEpochJournalError(RuntimeError):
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
        raise OnlineSemanticEpochJournalError(
            "semantic epoch must be finite canonical JSON"
        ) from exc


def canonical_digest(value: Any) -> str:
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _text(name: str, value: Any) -> str:
    if not isinstance(value, str) or not value.strip():
        raise OnlineSemanticEpochJournalError(f"{name} must be nonempty")
    return value


def _nonnegative_int(name: str, value: Any) -> int:
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise OnlineSemanticEpochJournalError(
            f"{name} must be a nonnegative integer"
        )
    return int(value)


def _validate_snapshot(
    resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]],
    proxy_active_requests: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, list[dict[str, Any]]], list[dict[str, str]]]:
    if not isinstance(resource_scope_bindings, Mapping):
        raise OnlineSemanticEpochJournalError(
            "resource_scope_bindings must be an object"
        )
    bindings: dict[str, list[dict[str, Any]]] = {}
    lease_keys: dict[tuple[str, str], str] = {}
    for raw_component, raw_rows in sorted(resource_scope_bindings.items()):
        component = _text("component_id", raw_component)
        if not isinstance(raw_rows, Sequence) or isinstance(
            raw_rows, (str, bytes)
        ):
            raise OnlineSemanticEpochJournalError(
                "component bindings must be a sequence"
            )
        rows = []
        for raw in raw_rows:
            if not isinstance(raw, Mapping):
                raise OnlineSemanticEpochJournalError(
                    "component binding must be an object"
                )
            row = dict(raw)
            root = _text("binding root_id", row.get("root_id"))
            continuation = _text(
                "binding application_continuation_id",
                row.get("application_continuation_id"),
            )
            _text("binding backend_session_id", row.get("backend_session_id"))
            key = (root, continuation)
            if key in lease_keys:
                raise OnlineSemanticEpochJournalError(
                    "continuation appears in multiple component bindings"
                )
            lease_keys[key] = component
            rows.append(row)
        bindings[component] = sorted(
            rows,
            key=lambda item: (
                str(item["root_id"]),
                str(item["application_continuation_id"]),
            ),
        )

    if not isinstance(proxy_active_requests, Sequence) or isinstance(
        proxy_active_requests, (str, bytes)
    ):
        raise OnlineSemanticEpochJournalError(
            "proxy_active_requests must be a sequence"
        )
    active = []
    seen = set()
    required = {"root_id", "continuation_id", "target_component_id"}
    for raw in proxy_active_requests:
        if not isinstance(raw, Mapping) or set(raw) != required:
            raise OnlineSemanticEpochJournalError(
                "active request must contain exactly root, continuation, and component"
            )
        row = {key: _text(f"active {key}", raw[key]) for key in sorted(required)}
        key = (row["root_id"], row["continuation_id"])
        if key in seen:
            raise OnlineSemanticEpochJournalError(
                "active continuation is duplicated"
            )
        if lease_keys.get(key) != row["target_component_id"]:
            raise OnlineSemanticEpochJournalError(
                "active request does not match the live lease table"
            )
        seen.add(key)
        active.append(row)
    active.sort(
        key=lambda item: (
            item["root_id"],
            item["continuation_id"],
            item["target_component_id"],
        )
    )
    return bindings, active


@dataclass(frozen=True)
class OnlineSemanticEpoch:
    run_id: str
    sequence: int
    semantic_generation: int
    event_id: str
    event_kind: str
    resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]]
    proxy_active_requests: Sequence[Mapping[str, Any]]
    published_at_unix_seconds: float
    published_at_monotonic_ns: int
    linearization_delay_ns: int
    previous_entry_digest: str | None
    entry_digest: str

    def to_mapping(self) -> Mapping[str, Any]:
        return {
            "schema_version": ENTRY_SCHEMA,
            "run_id": self.run_id,
            "sequence": self.sequence,
            "semantic_generation": self.semantic_generation,
            "event_id": self.event_id,
            "event_kind": self.event_kind,
            "resource_scope_bindings": self.resource_scope_bindings,
            "proxy_active_requests": self.proxy_active_requests,
            "published_at_unix_seconds": self.published_at_unix_seconds,
            "published_at_monotonic_ns": self.published_at_monotonic_ns,
            "linearization_delay_ns": self.linearization_delay_ns,
            "previous_entry_digest": self.previous_entry_digest,
            "entry_digest": self.entry_digest,
        }


class FileOnlineSemanticEpochJournal:
    """Durable, hash-chained semantic snapshot publisher."""

    def __init__(self, path: Path, *, run_id: str) -> None:
        self.path = Path(path).resolve()
        self.run_id = _text("run_id", run_id)
        self.lock_path = self.path.with_name(f".{self.path.name}.lock")

    def _empty(self) -> dict[str, Any]:
        body = {
            "schema_version": JOURNAL_SCHEMA,
            "run_id": self.run_id,
            "entries": [],
        }
        return {**body, "journal_digest": canonical_digest(body)}

    def _read_unlocked(self) -> dict[str, Any]:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return self._empty()
        except (OSError, json.JSONDecodeError) as exc:
            raise OnlineSemanticEpochJournalError(
                "cannot read semantic epoch journal"
            ) from exc
        if not isinstance(value, dict):
            raise OnlineSemanticEpochJournalError(
                "semantic epoch journal must be an object"
            )
        claimed = value.get("journal_digest")
        body = {key: item for key, item in value.items() if key != "journal_digest"}
        if claimed != canonical_digest(body):
            raise OnlineSemanticEpochJournalError("journal digest mismatch")
        if value.get("schema_version") != JOURNAL_SCHEMA:
            raise OnlineSemanticEpochJournalError("unexpected journal schema")
        if value.get("run_id") != self.run_id:
            raise OnlineSemanticEpochJournalError("journal run identity changed")
        entries = value.get("entries")
        if not isinstance(entries, list):
            raise OnlineSemanticEpochJournalError("journal entries must be a list")
        previous = None
        generation = -1
        identities = set()
        for sequence, entry in enumerate(entries, 1):
            if not isinstance(entry, dict):
                raise OnlineSemanticEpochJournalError("journal entry is malformed")
            entry_claim = entry.get("entry_digest")
            entry_body = {
                key: item for key, item in entry.items() if key != "entry_digest"
            }
            if entry_claim != canonical_digest(entry_body):
                raise OnlineSemanticEpochJournalError("entry digest mismatch")
            if entry.get("schema_version") != ENTRY_SCHEMA:
                raise OnlineSemanticEpochJournalError("unexpected entry schema")
            if int(entry.get("sequence", -1)) != sequence:
                raise OnlineSemanticEpochJournalError(
                    "semantic sequences are not contiguous"
                )
            current_generation = _nonnegative_int(
                "semantic_generation", entry.get("semantic_generation")
            )
            if current_generation <= generation:
                raise OnlineSemanticEpochJournalError(
                    "semantic generations are not strictly increasing"
                )
            event_id = _text("event_id", entry.get("event_id"))
            if event_id in identities:
                raise OnlineSemanticEpochJournalError("duplicate semantic event id")
            if entry.get("previous_entry_digest") != previous:
                raise OnlineSemanticEpochJournalError("entry hash chain is broken")
            previous = entry_claim
            generation = current_generation
            identities.add(event_id)
        return value

    def _write_unlocked(self, value: Mapping[str, Any]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(_canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _lock(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.lock_path.open("a+b")
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        return stream

    def publish(
        self,
        *,
        semantic_generation: int,
        event_id: str,
        event_kind: str,
        resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]],
        proxy_active_requests: Sequence[Mapping[str, Any]],
    ) -> OnlineSemanticEpoch:
        """Publish one snapshot without consulting any allocator or CMM."""

        started_ns = time.monotonic_ns()
        generation = _nonnegative_int(
            "semantic_generation", semantic_generation
        )
        identity = _text("event_id", event_id)
        kind = _text("event_kind", event_kind)
        bindings, active = _validate_snapshot(
            resource_scope_bindings, proxy_active_requests
        )
        stream = self._lock()
        try:
            journal = self._read_unlocked()
            for raw in journal["entries"]:
                if raw["event_id"] == identity:
                    same = (
                        int(raw["semantic_generation"]) == generation
                        and raw["event_kind"] == kind
                        and raw["resource_scope_bindings"] == bindings
                        and raw["proxy_active_requests"] == active
                    )
                    if not same:
                        raise OnlineSemanticEpochJournalError(
                            "semantic event replay changed its payload"
                        )
                    return _epoch_from_mapping(raw)
            if journal["entries"] and generation <= int(
                journal["entries"][-1]["semantic_generation"]
            ):
                raise OnlineSemanticEpochJournalError(
                    "semantic generation did not advance"
                )
            now_unix = time.time()
            now_ns = time.monotonic_ns()
            body = {
                "schema_version": ENTRY_SCHEMA,
                "run_id": self.run_id,
                "sequence": len(journal["entries"]) + 1,
                "semantic_generation": generation,
                "event_id": identity,
                "event_kind": kind,
                "resource_scope_bindings": bindings,
                "proxy_active_requests": active,
                "published_at_unix_seconds": now_unix,
                "published_at_monotonic_ns": now_ns,
                "linearization_delay_ns": now_ns - started_ns,
                "previous_entry_digest": (
                    journal["entries"][-1]["entry_digest"]
                    if journal["entries"]
                    else None
                ),
            }
            entry = {**body, "entry_digest": canonical_digest(body)}
            journal_body = {
                "schema_version": JOURNAL_SCHEMA,
                "run_id": self.run_id,
                "entries": [*journal["entries"], entry],
            }
            self._write_unlocked(
                {**journal_body, "journal_digest": canonical_digest(journal_body)}
            )
            return _epoch_from_mapping(entry)
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()

    def latest(self) -> OnlineSemanticEpoch | None:
        stream = self._lock()
        try:
            journal = self._read_unlocked()
            if not journal["entries"]:
                return None
            return _epoch_from_mapping(journal["entries"][-1])
        finally:
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
            stream.close()


class AppendOnlyOnlineSemanticEpochJournal:
    """O(1)-latest journal with an append-only, hash-chained audit log.

    The v1 reference rewrites and validates all historical snapshots on every
    publication.  That is useful for small fault tests but makes control-plane
    cost grow with an agent's turn count.  This implementation appends exactly
    one canonical entry, fsyncs it, and atomically advances a latest pointer.
    Normal reads touch only that pointer.  If a crash leaves a durable log tail
    beyond the pointer, the next reader validates and incorporates only that
    tail.
    """

    def __init__(self, path: Path, *, run_id: str) -> None:
        self.path = Path(path).resolve()
        self.run_id = _text("run_id", run_id)
        self.log_path = self.path.with_name(f"{self.path.name}.entries.jsonl")
        self.lock_path = self.path.with_name(f".{self.path.name}.lock")

    def _lock(self):
        self.lock_path.parent.mkdir(parents=True, exist_ok=True)
        stream = self.lock_path.open("a+b")
        fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        return stream

    def _validate_entry(
        self,
        value: Any,
        *,
        expected_previous: str | None,
        expected_sequence: int,
        minimum_generation: int,
    ) -> dict[str, Any]:
        if not isinstance(value, dict):
            raise OnlineSemanticEpochJournalError(
                "append-only semantic entry is malformed"
            )
        claimed = value.get("entry_digest")
        body = {key: item for key, item in value.items() if key != "entry_digest"}
        if claimed != canonical_digest(body):
            raise OnlineSemanticEpochJournalError(
                "append-only semantic entry digest mismatch"
            )
        if value.get("schema_version") != ENTRY_SCHEMA:
            raise OnlineSemanticEpochJournalError(
                "unexpected append-only semantic entry schema"
            )
        if value.get("run_id") != self.run_id:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic run identity changed"
            )
        if int(value.get("sequence", -1)) != expected_sequence:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic sequences are not contiguous"
            )
        generation = _nonnegative_int(
            "semantic_generation", value.get("semantic_generation")
        )
        if generation <= minimum_generation:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic generations are not strictly increasing"
            )
        if value.get("previous_entry_digest") != expected_previous:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic hash chain is broken"
            )
        _text("event_id", value.get("event_id"))
        _text("event_kind", value.get("event_kind"))
        bindings, active = _validate_snapshot(
            value.get("resource_scope_bindings"),
            value.get("proxy_active_requests"),
        )
        if bindings != value.get("resource_scope_bindings") or active != value.get(
            "proxy_active_requests"
        ):
            raise OnlineSemanticEpochJournalError(
                "append-only semantic snapshot is not canonical"
            )
        _epoch_from_mapping(value)
        return value

    def _read_pointer_unlocked(self) -> tuple[dict[str, Any], int] | None:
        try:
            value = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, json.JSONDecodeError) as exc:
            raise OnlineSemanticEpochJournalError(
                "cannot read append-only semantic latest pointer"
            ) from exc
        if not isinstance(value, dict):
            raise OnlineSemanticEpochJournalError(
                "append-only semantic latest pointer must be an object"
            )
        claimed = value.get("pointer_digest")
        body = {key: item for key, item in value.items() if key != "pointer_digest"}
        if claimed != canonical_digest(body):
            raise OnlineSemanticEpochJournalError(
                "append-only semantic latest pointer digest mismatch"
            )
        if value.get("schema_version") != APPEND_LATEST_SCHEMA:
            raise OnlineSemanticEpochJournalError(
                "unexpected append-only semantic latest schema"
            )
        if value.get("run_id") != self.run_id:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic latest run identity changed"
            )
        entry = value.get("entry")
        if not isinstance(entry, dict):
            raise OnlineSemanticEpochJournalError(
                "append-only semantic latest entry is missing"
            )
        validated = self._validate_entry(
            entry,
            expected_previous=entry.get("previous_entry_digest"),
            expected_sequence=int(entry.get("sequence", -1)),
            minimum_generation=int(entry.get("semantic_generation", -1)) - 1,
        )
        size = _nonnegative_int("log_size_bytes", value.get("log_size_bytes"))
        return validated, size

    def _write_pointer_unlocked(
        self, entry: Mapping[str, Any], *, log_size_bytes: int
    ) -> None:
        body = {
            "schema_version": APPEND_LATEST_SCHEMA,
            "run_id": self.run_id,
            "entry": dict(entry),
            "log_path": str(self.log_path),
            "log_size_bytes": int(log_size_bytes),
        }
        value = {**body, "pointer_digest": canonical_digest(body)}
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(
            f".{self.path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
        )
        with temporary.open("x", encoding="utf-8") as stream:
            stream.write(_canonical(value) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.path)
        directory_fd = os.open(self.path.parent, os.O_RDONLY | os.O_DIRECTORY)
        try:
            os.fsync(directory_fd)
        finally:
            os.close(directory_fd)

    def _recover_tail_unlocked(
        self,
    ) -> tuple[dict[str, Any] | None, int]:
        pointer = self._read_pointer_unlocked()
        previous = None if pointer is None else pointer[0]
        offset = 0 if pointer is None else pointer[1]
        try:
            log_size = self.log_path.stat().st_size
        except FileNotFoundError:
            if pointer is not None:
                raise OnlineSemanticEpochJournalError(
                    "append-only semantic audit log is missing"
                )
            return None, 0
        if log_size < offset:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic audit log was truncated"
            )
        if log_size == offset:
            return previous, offset

        expected_digest = None if previous is None else previous["entry_digest"]
        expected_sequence = 1 if previous is None else int(previous["sequence"]) + 1
        minimum_generation = (
            -1 if previous is None else int(previous["semantic_generation"])
        )
        with self.log_path.open("rb") as stream:
            stream.seek(offset)
            while stream.tell() < log_size:
                raw = stream.readline()
                if not raw or not raw.endswith(b"\n"):
                    raise OnlineSemanticEpochJournalError(
                        "append-only semantic audit tail is incomplete"
                    )
                try:
                    value = json.loads(raw.decode("utf-8"))
                except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                    raise OnlineSemanticEpochJournalError(
                        "append-only semantic audit entry is invalid JSON"
                    ) from exc
                previous = self._validate_entry(
                    value,
                    expected_previous=expected_digest,
                    expected_sequence=expected_sequence,
                    minimum_generation=minimum_generation,
                )
                expected_digest = previous["entry_digest"]
                expected_sequence += 1
                minimum_generation = int(previous["semantic_generation"])
            recovered_size = stream.tell()
        if recovered_size != log_size or previous is None:
            raise OnlineSemanticEpochJournalError(
                "append-only semantic audit recovery did not reach EOF"
            )
        self._write_pointer_unlocked(previous, log_size_bytes=recovered_size)
        return previous, recovered_size

    def publish(
        self,
        *,
        semantic_generation: int,
        event_id: str,
        event_kind: str,
        resource_scope_bindings: Mapping[str, Sequence[Mapping[str, Any]]],
        proxy_active_requests: Sequence[Mapping[str, Any]],
    ) -> OnlineSemanticEpoch:
        started_ns = time.monotonic_ns()
        generation = _nonnegative_int("semantic_generation", semantic_generation)
        identity = _text("event_id", event_id)
        kind = _text("event_kind", event_kind)
        bindings, active = _validate_snapshot(
            resource_scope_bindings, proxy_active_requests
        )
        lock = self._lock()
        try:
            previous, offset = self._recover_tail_unlocked()
            if previous is not None and previous["event_id"] == identity:
                same = (
                    int(previous["semantic_generation"]) == generation
                    and previous["event_kind"] == kind
                    and previous["resource_scope_bindings"] == bindings
                    and previous["proxy_active_requests"] == active
                )
                if not same:
                    raise OnlineSemanticEpochJournalError(
                        "semantic event replay changed its payload"
                    )
                return _epoch_from_mapping(previous)
            if previous is not None and generation <= int(
                previous["semantic_generation"]
            ):
                raise OnlineSemanticEpochJournalError(
                    "semantic generation did not advance"
                )
            now_unix = time.time()
            now_ns = time.monotonic_ns()
            body = {
                "schema_version": ENTRY_SCHEMA,
                "run_id": self.run_id,
                "sequence": 1 if previous is None else int(previous["sequence"]) + 1,
                "semantic_generation": generation,
                "event_id": identity,
                "event_kind": kind,
                "resource_scope_bindings": bindings,
                "proxy_active_requests": active,
                "published_at_unix_seconds": now_unix,
                "published_at_monotonic_ns": now_ns,
                "linearization_delay_ns": now_ns - started_ns,
                "previous_entry_digest": (
                    None if previous is None else previous["entry_digest"]
                ),
            }
            entry = {**body, "entry_digest": canonical_digest(body)}
            self.log_path.parent.mkdir(parents=True, exist_ok=True)
            line = (_canonical(entry) + "\n").encode("utf-8")
            with self.log_path.open("ab") as stream:
                if stream.tell() != offset:
                    raise OnlineSemanticEpochJournalError(
                        "append-only semantic audit offset changed under lock"
                    )
                stream.write(line)
                stream.flush()
                os.fsync(stream.fileno())
                committed_size = stream.tell()
            self._write_pointer_unlocked(
                entry, log_size_bytes=committed_size
            )
            return _epoch_from_mapping(entry)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()

    def latest(self) -> OnlineSemanticEpoch | None:
        lock = self._lock()
        try:
            entry, _offset = self._recover_tail_unlocked()
            return None if entry is None else _epoch_from_mapping(entry)
        finally:
            fcntl.flock(lock.fileno(), fcntl.LOCK_UN)
            lock.close()


def _epoch_from_mapping(value: Mapping[str, Any]) -> OnlineSemanticEpoch:
    published_unix = float(value["published_at_unix_seconds"])
    if not math.isfinite(published_unix):
        raise OnlineSemanticEpochJournalError("publication time must be finite")
    return OnlineSemanticEpoch(
        run_id=str(value["run_id"]),
        sequence=int(value["sequence"]),
        semantic_generation=int(value["semantic_generation"]),
        event_id=str(value["event_id"]),
        event_kind=str(value["event_kind"]),
        resource_scope_bindings=value["resource_scope_bindings"],
        proxy_active_requests=value["proxy_active_requests"],
        published_at_unix_seconds=published_unix,
        published_at_monotonic_ns=int(value["published_at_monotonic_ns"]),
        linearization_delay_ns=int(value["linearization_delay_ns"]),
        previous_entry_digest=value.get("previous_entry_digest"),
        entry_digest=str(value["entry_digest"]),
    )
