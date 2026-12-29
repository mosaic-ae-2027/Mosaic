from __future__ import annotations

import json
import os
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping


class AdmissionBarrierError(RuntimeError):
    pass


def _atomic_write(path: Path, value: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(
        f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp"
    )
    temporary.write_text(
        json.dumps(value, sort_keys=True) + "\n", encoding="utf-8"
    )
    temporary.replace(path)


@dataclass
class FileAdmissionBarrier:
    """Evaluation-only barrier for one pre-registered materialized request."""

    root_id: str
    sequence: int
    agent: str
    ready_path: Path
    release_path: Path
    timeout_s: float
    poll_interval_s: float
    cancel_event: threading.Event | None = field(default=None, repr=False)
    _claimed: bool = field(default=False, init=False, repr=False)
    _lock: threading.Lock = field(
        default_factory=threading.Lock, init=False, repr=False
    )

    @classmethod
    def from_environment(
        cls, root_id: str, cancel_event: threading.Event | None
    ) -> "FileAdmissionBarrier | None":
        raw = os.getenv("OPENCODE_AME_ADMISSION_BARRIER_CONFIG", "").strip()
        if not raw:
            return None
        path = Path(raw).resolve()
        try:
            config = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise AdmissionBarrierError(
                f"cannot load admission barrier: {path}"
            ) from exc
        if config.get("schema_version") != "ame.opencode-admission-barrier.v1":
            raise AdmissionBarrierError("unexpected admission-barrier schema")
        target = (config.get("targets") or {}).get(root_id)
        if target is None:
            return None
        ready_dir = Path(str(config["ready_dir"])).resolve()
        return cls(
            root_id=root_id,
            sequence=int(target["sequence"]),
            agent=str(target["agent"]),
            ready_path=ready_dir / f"{root_id}.json",
            release_path=Path(str(config["release_path"])).resolve(),
            timeout_s=float(config["timeout_s"]),
            poll_interval_s=float(config.get("poll_interval_s", 0.05)),
            cancel_event=cancel_event,
        )

    def wait_if_target(
        self,
        *,
        completed_request_count: int,
        agent: str | None,
        application_id: str,
        parent_application_id: str | None,
        request_shape: Mapping[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        with self._lock:
            if (
                self._claimed
                or completed_request_count != self.sequence
                or agent != self.agent
            ):
                return None
            self._claimed = True
        arrived_unix = time.time()
        arrived_monotonic = time.monotonic()
        ready = {
            "schema_version": "ame.opencode-admission-ready.v1",
            "root_id": self.root_id,
            "sequence": self.sequence,
            "agent": self.agent,
            "application_continuation_id": application_id,
            "parent_application_continuation_id": parent_application_id,
            "request_shape": None if request_shape is None else dict(request_shape),
            "arrived_at_unix_seconds": arrived_unix,
            "arrived_at_monotonic_seconds": arrived_monotonic,
        }
        _atomic_write(self.ready_path, ready)
        deadline = arrived_monotonic + self.timeout_s
        while not self.release_path.is_file():
            if self.cancel_event is not None and self.cancel_event.is_set():
                raise AdmissionBarrierError("admission barrier cancelled")
            if time.monotonic() >= deadline:
                raise AdmissionBarrierError("admission barrier release timed out")
            time.sleep(self.poll_interval_s)
        try:
            release = json.loads(
                self.release_path.read_text(encoding="utf-8")
            )
        except (OSError, json.JSONDecodeError) as exc:
            raise AdmissionBarrierError(
                "admission barrier release is invalid"
            ) from exc
        if release.get("schema_version") != "ame.opencode-admission-release.v1":
            raise AdmissionBarrierError("unexpected admission release schema")
        return {
            **ready,
            "release_id": release.get("release_id"),
            "released_at_unix_seconds": time.time(),
            "barrier_wait_seconds": time.monotonic() - arrived_monotonic,
        }
