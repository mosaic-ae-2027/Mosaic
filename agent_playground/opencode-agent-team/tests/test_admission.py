from __future__ import annotations

import json
import threading
import time
from pathlib import Path

from opencode_agent_team.admission import FileAdmissionBarrier


def test_barrier_is_inert_without_explicit_environment(monkeypatch):
    monkeypatch.delenv("OPENCODE_AME_ADMISSION_BARRIER_CONFIG", raising=False)
    assert FileAdmissionBarrier.from_environment("root-a", None) is None


def test_exact_target_materializes_then_waits_for_release(
    tmp_path: Path, monkeypatch
):
    ready_dir = tmp_path / "ready"
    release_path = tmp_path / "release.json"
    config_path = tmp_path / "config.json"
    config_path.write_text(
        json.dumps(
            {
                "schema_version": "ame.opencode-admission-barrier.v1",
                "ready_dir": str(ready_dir),
                "release_path": str(release_path),
                "timeout_s": 5,
                "poll_interval_s": 0.001,
                "targets": {
                    "root-a": {"sequence": 3, "agent": "reviewer"}
                },
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "OPENCODE_AME_ADMISSION_BARRIER_CONFIG", str(config_path)
    )
    barrier = FileAdmissionBarrier.from_environment("root-a", None)
    assert barrier is not None
    result = {}

    def wait() -> None:
        result["value"] = barrier.wait_if_target(
            completed_request_count=3,
            agent="reviewer",
            application_id="child-a",
            parent_application_id="parent-a",
            request_shape={
                "requested_generation_bound_tokens": 16384,
                "message_count": 2,
                "serialized_chars": 400,
            },
        )

    thread = threading.Thread(target=wait)
    thread.start()
    deadline = time.monotonic() + 2
    while not (ready_dir / "root-a.json").is_file() and time.monotonic() < deadline:
        time.sleep(0.001)
    assert thread.is_alive()
    ready = json.loads((ready_dir / "root-a.json").read_text())
    assert ready["sequence"] == 3
    assert ready["application_continuation_id"] == "child-a"
    assert ready["request_shape"] == {
        "requested_generation_bound_tokens": 16384,
        "message_count": 2,
        "serialized_chars": 400,
    }
    release_temporary = release_path.with_suffix(".tmp")
    release_temporary.write_text(
        json.dumps(
            {
                "schema_version": "ame.opencode-admission-release.v1",
                "release_id": "release-1",
            }
        ),
        encoding="utf-8",
    )
    release_temporary.replace(release_path)
    thread.join(timeout=2)
    assert not thread.is_alive()
    assert result["value"]["release_id"] == "release-1"
    assert barrier.wait_if_target(
        completed_request_count=3,
        agent="reviewer",
        application_id="duplicate",
        parent_application_id="parent-a",
    ) is None
