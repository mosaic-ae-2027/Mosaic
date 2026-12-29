"""Frozen, open-loop arrival schedules shared by independent agent runners."""
from __future__ import annotations

import json
import math
import os
import threading
import time
from pathlib import Path
from typing import Any, Iterable


def load_schedule(workflow: str, source_ids: Iterable[str]) -> list[dict[str, Any]] | None:
    path = os.environ.get("HYBRID_ARRIVAL_MANIFEST", "")
    if not path:
        return None
    rows = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
    rows = [row for row in rows if row["workflow"] == workflow]
    expected = list(source_ids)
    actual = [str(row["trace_id"]) for row in rows]
    if len(set(actual)) != len(actual) or len(set(expected)) != len(expected):
        raise ValueError("hybrid source identities must be unique")
    if set(actual) != set(expected):
        raise ValueError(f"hybrid {workflow} manifest and loaded sources differ")
    if any(not math.isfinite(float(row["arrival_offset_s"])) or float(row["arrival_offset_s"]) < 0 for row in rows):
        raise ValueError("hybrid arrival offsets must be finite and nonnegative")
    return sorted(rows, key=lambda row: (float(row["arrival_offset_s"]), row["program_id"]))


def wait_for_origin(workflow: str, cancel_event: threading.Event | None = None) -> float:
    origin = Path(os.environ["HYBRID_T0_PATH"])
    ready_dir = Path(os.environ["HYBRID_READY_DIR"])
    ready_dir.mkdir(parents=True, exist_ok=True)
    ready = ready_dir / f"{workflow}.json"
    ready.write_text(json.dumps({"workflow": workflow, "pid": os.getpid(), "ready_monotonic_ns": time.monotonic_ns()}) + "\n")
    while not origin.exists():
        if cancel_event is not None and cancel_event.wait(0.1):
            raise InterruptedError("cancelled while waiting for hybrid origin")
        if cancel_event is None:
            time.sleep(0.1)
    value = json.loads(origin.read_text())
    return int(value["monotonic_ns"]) / 1e9


class EventWriter:
    def __init__(self, workflow: str):
        self.workflow = workflow
        self.path = os.environ.get("HYBRID_PROGRAM_EVENTS", "")
        self.lock = threading.Lock()
        if self.path:
            Path(self.path).parent.mkdir(parents=True, exist_ok=True)

    def write(self, kind: str, **values: Any) -> None:
        if not self.path:
            return
        row = {"event": kind, "workflow": self.workflow, "monotonic_ns": time.monotonic_ns(), "unix_s": time.time(), **values}
        data = (json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n").encode()
        with self.lock:
            fd = os.open(self.path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
            try:
                os.write(fd, data)
            finally:
                os.close(fd)
