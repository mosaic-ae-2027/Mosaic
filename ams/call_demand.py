"""Nonblocking AMS publication at component-call boundaries.

The agent integration announces a materialized logical call before it waits on
the downstream component.  The tracker keeps root/call identities in process
and publishes only per-component aggregate root mass.  A local CMM adapter may
consume that aggregate; the GMM never reads this journal directly.
"""

from __future__ import annotations

import json
import os
import queue
import threading
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Iterator, Mapping


SCHEMA = "ams.component-demand-summary.v1"


class AMSCallDemandError(RuntimeError):
    pass


def _component_ids(values: Iterable[str]) -> tuple[str, ...]:
    result = tuple(sorted({str(value).strip() for value in values if str(value).strip()}))
    if not result:
        raise AMSCallDemandError("component call must have at least one target")
    return result


def _atomic_write_json(path: Path, value: Mapping[str, Any], token: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.{token}.tmp")
    with temporary.open("w", encoding="utf-8") as stream:
        json.dump(value, stream, sort_keys=True, separators=(",", ":"))
        stream.write("\n")
        stream.flush()
        os.fsync(stream.fileno())
    os.replace(temporary, path)


@dataclass
class AMSCallHooks:
    """Lightweight framework hook for one logical component call.

    A logical call may lower to several deterministic component invocations,
    such as Embedder followed by IVF.  Those targets are declared by the
    integration once; application code supplies only its existing root ID.
    Publication is coalesced on a background thread so filesystem work is not
    performed on the agent request path.
    """

    journal_path: Path
    declared_component_ids: tuple[str, ...]
    _active: dict[tuple[str, str], tuple[str, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    _reachable: dict[str, tuple[str, ...]] = field(
        default_factory=dict, init=False, repr=False
    )
    _route_hits_by_root: dict[str, set[str]] = field(
        default_factory=dict, init=False, repr=False
    )
    _route_calls_by_root: dict[str, dict[str, int]] = field(
        default_factory=dict, init=False, repr=False
    )
    _generation: int = field(default=0, init=False)
    _announced_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _completed_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _route_started_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _route_completed_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _route_hit_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _route_completed_hit_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _completed_route_calls_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _completed_route_call_squares_by_component: dict[str, int] = field(
        default_factory=dict, init=False, repr=False
    )
    _lock: threading.RLock = field(default_factory=threading.RLock, init=False, repr=False)
    _queue: queue.Queue[dict[str, Any] | None] = field(
        default_factory=queue.Queue, init=False, repr=False
    )
    _worker_error: BaseException | None = field(default=None, init=False, repr=False)
    _closed: bool = field(default=False, init=False)
    _token: str = field(default_factory=lambda: uuid.uuid4().hex, init=False, repr=False)
    _worker: threading.Thread = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self.journal_path = Path(self.journal_path).resolve()
        self.declared_component_ids = _component_ids(self.declared_component_ids)
        self._announced_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._completed_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._route_started_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._route_completed_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._route_hit_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._route_completed_hit_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._completed_route_calls_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._completed_route_call_squares_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        self._worker = threading.Thread(
            target=self._run,
            name="ams-call-demand-publisher",
            daemon=True,
        )
        self._worker.start()
        with self._lock:
            self._enqueue_locked()

    @classmethod
    def from_env(cls) -> "AMSCallHooks | None":
        raw_path = os.getenv("AMS_COMPONENT_DEMAND_PATH", "").strip()
        if not raw_path:
            return None
        components = _component_ids(
            os.getenv(
                "AMS_COMPONENT_IDS",
                os.getenv(
                    "AMS_RETRIEVAL_COMPONENT_IDS", "embedder,vector-index"
                ),
            ).split(",")
        )
        return cls(Path(raw_path), components)

    def _snapshot_locked(self) -> dict[str, Any]:
        calls_by_component = {component: 0 for component in self.declared_component_ids}
        roots_by_component = {
            component: set() for component in self.declared_component_ids
        }
        reachable_roots_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        active_hit_roots_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        active_route_calls_by_component = {
            component: 0 for component in self.declared_component_ids
        }
        for (root_id, _call_id), components in self._active.items():
            for component in components:
                calls_by_component[component] += 1
                roots_by_component[component].add(root_id)
        for components in self._reachable.values():
            for component in components:
                reachable_roots_by_component[component] += 1
        for root, hits in self._route_hits_by_root.items():
            calls = self._route_calls_by_root.get(root, {})
            for component in hits:
                active_hit_roots_by_component[component] += 1
                active_route_calls_by_component[component] += int(
                    calls.get(component, 0)
                )
        return {
            "schema_version": SCHEMA,
            "semantic_generation": self._generation,
            "components": {
                component: {
                    "materialized_call_count": calls_by_component[component],
                    "successor_root_count": len(roots_by_component[component]),
                    "reachable_root_count": reachable_roots_by_component[component],
                    "announced_call_count": self._announced_by_component[component],
                    "completed_call_count": self._completed_by_component[component],
                    "route_started_root_count": self._route_started_by_component[
                        component
                    ],
                    "route_completed_root_count": self._route_completed_by_component[
                        component
                    ],
                    "route_hit_root_count": self._route_hit_by_component[component],
                    "route_completed_hit_root_count": (
                        self._route_completed_hit_by_component[component]
                    ),
                    "active_hit_root_count": active_hit_roots_by_component[
                        component
                    ],
                    "active_route_call_count": active_route_calls_by_component[
                        component
                    ],
                    "completed_route_call_count": (
                        self._completed_route_calls_by_component[component]
                    ),
                    "completed_route_call_square_sum": (
                        self._completed_route_call_squares_by_component[component]
                    ),
                }
                for component in self.declared_component_ids
            },
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        }

    def _enqueue_locked(self) -> None:
        if self._closed:
            raise AMSCallDemandError("AMS call hooks are closed")
        if self._worker_error is not None:
            raise AMSCallDemandError(
                f"AMS call publisher failed: {self._worker_error}"
            ) from self._worker_error
        while True:
            try:
                pending = self._queue.get_nowait()
            except queue.Empty:
                break
            if pending is None:
                self._queue.task_done()
                raise AMSCallDemandError("AMS call publisher is closing")
            self._queue.task_done()
        self._queue.put_nowait(self._snapshot_locked())

    def enter(
        self,
        *,
        root_id: str,
        call_id: str,
        component_ids: Iterable[str] | None = None,
    ) -> None:
        root = str(root_id).strip()
        call = str(call_id).strip()
        if not root or not call:
            raise AMSCallDemandError("root_id and call_id must be nonempty")
        components = _component_ids(
            self.declared_component_ids if component_ids is None else component_ids
        )
        if not set(components).issubset(self.declared_component_ids):
            raise AMSCallDemandError("component call is outside the declared route")
        key = (root, call)
        with self._lock:
            prior = self._active.get(key)
            if prior is not None:
                if prior != components:
                    raise AMSCallDemandError("replayed call changed its component route")
                return
            self._active[key] = components
            for component in components:
                self._announced_by_component[component] += 1
                route = self._reachable.get(root)
                hits = self._route_hits_by_root.get(root)
                if route is not None and component in route and hits is not None:
                    self._route_calls_by_root[root][component] += 1
                    if component not in hits:
                        hits.add(component)
                        self._route_hit_by_component[component] += 1
            self._generation += 1
            self._enqueue_locked()

    def enter_route(
        self,
        *,
        root_id: str,
        reachable_component_ids: Iterable[str] | None = None,
    ) -> None:
        """Publish a live program frontier without predicting a concrete call.

        The route says only that a still-running root can reach these framework
        components.  Whether it actually does so is learned causally from the
        route hit/completion counters by each CMM; no replay trajectory or DAG
        is supplied to the allocator.
        """

        root = str(root_id).strip()
        if not root:
            raise AMSCallDemandError("root_id must be nonempty")
        components = _component_ids(
            self.declared_component_ids
            if reachable_component_ids is None
            else reachable_component_ids
        )
        if not set(components).issubset(self.declared_component_ids):
            raise AMSCallDemandError("program route is outside the declared route")
        with self._lock:
            prior = self._reachable.get(root)
            if prior is not None:
                if prior != components:
                    raise AMSCallDemandError("live root changed its reachable route")
                return
            self._reachable[root] = components
            self._route_hits_by_root[root] = set()
            self._route_calls_by_root[root] = {
                component: 0 for component in components
            }
            for component in components:
                self._route_started_by_component[component] += 1
            self._generation += 1
            self._enqueue_locked()

    def exit_route(self, *, root_id: str) -> None:
        root = str(root_id).strip()
        with self._lock:
            components = self._reachable.pop(root, None)
            hits = self._route_hits_by_root.pop(root, set())
            calls = self._route_calls_by_root.pop(root, {})
            if components is None:
                raise AMSCallDemandError("cannot exit an inactive program route")
            for component in components:
                self._route_completed_by_component[component] += 1
                if component in hits:
                    self._route_completed_hit_by_component[component] += 1
                    count = int(calls.get(component, 0))
                    self._completed_route_calls_by_component[component] += count
                    self._completed_route_call_squares_by_component[
                        component
                    ] += count * count
            self._generation += 1
            self._enqueue_locked()

    def exit(self, *, root_id: str, call_id: str) -> None:
        key = (str(root_id).strip(), str(call_id).strip())
        with self._lock:
            components = self._active.pop(key, None)
            if components is None:
                raise AMSCallDemandError("cannot exit an inactive component call")
            for component in components:
                self._completed_by_component[component] += 1
            self._generation += 1
            self._enqueue_locked()

    @contextmanager
    def component_call(
        self,
        *,
        root_id: str,
        call_id: str,
        component_ids: Iterable[str] | None = None,
    ) -> Iterator[None]:
        self.enter(
            root_id=root_id,
            call_id=call_id,
            component_ids=component_ids,
        )
        try:
            yield
        finally:
            self.exit(root_id=root_id, call_id=call_id)

    @contextmanager
    def program_route(
        self,
        *,
        root_id: str,
        reachable_component_ids: Iterable[str] | None = None,
    ) -> Iterator[None]:
        self.enter_route(
            root_id=root_id,
            reachable_component_ids=reachable_component_ids,
        )
        try:
            yield
        finally:
            self.exit_route(root_id=root_id)

    def _run(self) -> None:
        while True:
            item = self._queue.get()
            try:
                if item is None:
                    return
                _atomic_write_json(self.journal_path, item, self._token)
            except BaseException as exc:
                self._worker_error = exc
            finally:
                self._queue.task_done()

    def flush(self) -> None:
        self._queue.join()
        if self._worker_error is not None:
            raise AMSCallDemandError(
                f"AMS call publisher failed: {self._worker_error}"
            ) from self._worker_error

    def close(self) -> None:
        with self._lock:
            if self._closed:
                self.flush()
                return
            self._active.clear()
            self._reachable.clear()
            self._route_hits_by_root.clear()
            self._route_calls_by_root.clear()
            self._generation += 1
            self._enqueue_locked()
            self._closed = True
            self._queue.put_nowait(None)
        self._queue.join()
        self._worker.join(timeout=5.0)
        if self._worker.is_alive():
            raise AMSCallDemandError("AMS call publisher did not stop")
        if self._worker_error is not None:
            raise AMSCallDemandError(
                f"AMS call publisher failed: {self._worker_error}"
            ) from self._worker_error


def read_component_demand_summary(
    path: str | Path, component_instance_id: str
) -> Mapping[str, Any]:
    """Read one component aggregate without exposing program identities."""

    value = json.loads(Path(path).read_text(encoding="utf-8"))
    if value.get("schema_version") != SCHEMA:
        raise AMSCallDemandError("unexpected AMS component-demand schema")
    components = value.get("components")
    if not isinstance(components, Mapping):
        raise AMSCallDemandError("AMS component-demand table is malformed")
    component = str(component_instance_id)
    row = components.get(component) or {
        "materialized_call_count": 0,
        "successor_root_count": 0,
        "reachable_root_count": 0,
    }
    return {
        "schema_version": SCHEMA,
        "component_instance_id": component,
        "semantic_generation": int(value.get("semantic_generation", 0)),
        "materialized_call_count": int(row.get("materialized_call_count", 0)),
        "successor_root_count": int(row.get("successor_root_count", 0)),
        "reachable_root_count": int(row.get("reachable_root_count", 0)),
        "announced_call_count": int(row.get("announced_call_count", 0)),
        "completed_call_count": int(row.get("completed_call_count", 0)),
        "route_started_root_count": int(row.get("route_started_root_count", 0)),
        "route_completed_root_count": int(
            row.get("route_completed_root_count", 0)
        ),
        "route_hit_root_count": int(row.get("route_hit_root_count", 0)),
        "route_completed_hit_root_count": int(
            row.get("route_completed_hit_root_count", 0)
        ),
        "active_hit_root_count": int(row.get("active_hit_root_count", 0)),
        "active_route_call_count": int(row.get("active_route_call_count", 0)),
        "completed_route_call_count": int(
            row.get("completed_route_call_count", 0)
        ),
        "completed_route_call_square_sum": int(
            row.get("completed_route_call_square_sum", 0)
        ),
        "route_lifetime_counters_present": bool(
            "completed_route_call_count" in row
        ),
        "raw_root_ids_exposed": False,
        "raw_call_ids_exposed": False,
    }


def read_component_demand_summary_or_empty(
    path: str | Path, component_instance_id: str
) -> Mapping[str, Any]:
    """Read one aggregate, treating an unpublished journal as no PL demand.

    Agent and controller processes can start in either order.  Absence of the
    first publication must therefore degrade to the OS-only state rather than
    prevent a CMM from publishing quotes.  A present but malformed journal is
    still rejected: only the startup race is tolerated.
    """

    try:
        return read_component_demand_summary(path, component_instance_id)
    except FileNotFoundError:
        component = str(component_instance_id)
        return {
            "schema_version": SCHEMA,
            "component_instance_id": component,
            "semantic_generation": 0,
            "materialized_call_count": 0,
            "successor_root_count": 0,
            "reachable_root_count": 0,
            "announced_call_count": 0,
            "completed_call_count": 0,
            "route_started_root_count": 0,
            "route_completed_root_count": 0,
            "route_hit_root_count": 0,
            "route_completed_hit_root_count": 0,
            "active_hit_root_count": 0,
            "active_route_call_count": 0,
            "completed_route_call_count": 0,
            "completed_route_call_square_sum": 0,
            "route_lifetime_counters_present": True,
            "raw_root_ids_exposed": False,
            "raw_call_ids_exposed": False,
        }
