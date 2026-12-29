"""CMM-private lowering of component calls into the AMS weight FSM."""

from __future__ import annotations

import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterable, Iterator


@dataclass(frozen=True)
class ActiveWeightCall:
    root_id: str
    call_id: str
    component_id: str
    unit_ids: tuple[str, ...]
    entered_at_ns: int


class WeightCallTracker:
    """Track ACTIVE/IDLE shared-weight state without exporting local objects.

    Dense-weight CMMs omit ``unit_ids`` and treat the component as one object.
    Sparse-weight CMMs pass opaque unit identifiers selected by their own query
    planner.  Only the owning CMM reads those identifiers; a GMM-facing summary
    contains aggregate demand and never exposes them.
    """

    def __init__(self, component_id: str):
        if not isinstance(component_id, str) or not component_id.strip():
            raise ValueError("component_id must be nonempty")
        self.component_id = component_id
        self._active: dict[tuple[str, str], ActiveWeightCall] = {}
        self._generation = 0
        self._lock = threading.RLock()

    def enter(
        self,
        *,
        root_id: str,
        call_id: str,
        unit_ids: Iterable[object] = (),
    ) -> ActiveWeightCall:
        if not root_id or not call_id:
            raise ValueError("root_id and call_id must be nonempty")
        key = (str(root_id), str(call_id))
        units = tuple(sorted({str(unit) for unit in unit_ids}))
        call = ActiveWeightCall(
            root_id=key[0],
            call_id=key[1],
            component_id=self.component_id,
            unit_ids=units,
            entered_at_ns=time.monotonic_ns(),
        )
        with self._lock:
            prior = self._active.get(key)
            if prior is not None:
                if prior.unit_ids != units:
                    raise RuntimeError("active weight call changed its unit set")
                return prior
            self._active[key] = call
            self._generation += 1
        return call

    def exit(self, *, root_id: str, call_id: str) -> None:
        key = (str(root_id), str(call_id))
        with self._lock:
            if self._active.pop(key, None) is None:
                raise RuntimeError("cannot exit an inactive weight call")
            self._generation += 1

    @contextmanager
    def active_call(
        self,
        *,
        root_id: str,
        call_id: str,
        unit_ids: Iterable[object] = (),
    ) -> Iterator[ActiveWeightCall]:
        call = self.enter(root_id=root_id, call_id=call_id, unit_ids=unit_ids)
        try:
            yield call
        finally:
            self.exit(root_id=root_id, call_id=call_id)

    def private_snapshot(self) -> dict:
        """Return identity and unit detail for the owning CMM only."""
        with self._lock:
            rows = sorted(
                self._active.values(),
                key=lambda item: (item.root_id, item.call_id),
            )
            return {
                "schema_version": "ams.weight-state.private.v1",
                "component_id": self.component_id,
                "generation": self._generation,
                "state": "ACTIVE" if rows else "IDLE",
                "active_calls": [
                    {
                        "root_id": item.root_id,
                        "call_id": item.call_id,
                        "unit_ids": list(item.unit_ids),
                        "entered_at_ns": item.entered_at_ns,
                    }
                    for item in rows
                ],
            }

    def public_summary(self) -> dict:
        """Return the component-neutral aggregate safe for CMM→GMM quotes."""
        with self._lock:
            roots = {item.root_id for item in self._active.values()}
            return {
                "schema_version": "ams.weight-demand-summary.v1",
                "semantic_generation": self._generation,
                "active_call_count": len(self._active),
                "active_root_count": len(roots),
            }
