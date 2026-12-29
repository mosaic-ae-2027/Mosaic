from __future__ import annotations

import json
import multiprocessing
from pathlib import Path

import pytest

from opencode_agent_team.event_ordinal import (
    EventOrdinalError,
    FileEventOrdinalCoordinator,
)


def _claim_in_process(
    directory: str,
    root_id: str,
    barrier: multiprocessing.synchronize.Barrier,
    queue: multiprocessing.queues.Queue,
) -> None:
    coordinator = FileEventOrdinalCoordinator(
        run_id="f1-test",
        directory=Path(directory),
        trigger_ordinal=4,
        expected_event_count=8,
    )
    barrier.wait()
    claim = coordinator.claim(
        {
            "capture_id": f"capture-{root_id}",
            "root_id": root_id,
            "sequence": 7,
            "agent": "reviewer",
        }
    )
    queue.put(claim.to_mapping())


def test_cross_process_claims_are_contiguous_hash_chained_and_have_one_trigger(
    tmp_path: Path,
):
    context = multiprocessing.get_context("fork")
    barrier = context.Barrier(8)
    queue = context.Queue()
    processes = [
        context.Process(
            target=_claim_in_process,
            args=(str(tmp_path), f"root-{index}", barrier, queue),
        )
        for index in range(8)
    ]
    for process in processes:
        process.start()
    claims = [queue.get(timeout=10) for _ in processes]
    for process in processes:
        process.join(timeout=10)
        assert process.exitcode == 0

    assert sorted(item["ordinal"] for item in claims) == list(range(1, 9))
    triggers = [item for item in claims if item["is_trigger"]]
    assert len(triggers) == 1
    assert triggers[0]["ordinal"] == 4
    coordinator = FileEventOrdinalCoordinator(
        run_id="f1-test",
        directory=tmp_path,
        trigger_ordinal=4,
        expected_event_count=8,
    )
    manifest = coordinator.validate_manifest()
    assert len(manifest["entries"]) == 8
    assert len({item["event_identity_digest"] for item in manifest["entries"]}) == 8
    assert not list(tmp_path.glob("*.tmp"))


def test_duplicate_identity_is_idempotent_and_does_not_consume_an_ordinal(
    tmp_path: Path,
):
    coordinator = FileEventOrdinalCoordinator(
        run_id="f1-test",
        directory=tmp_path,
        trigger_ordinal=4,
        expected_event_count=8,
    )
    identity = {"capture_id": "capture-a", "root_id": "root-a"}
    first = coordinator.claim(identity)
    replay = coordinator.claim(identity)

    assert first.ordinal == replay.ordinal == 1
    assert first.idempotent_replay is False
    assert replay.idempotent_replay is True
    assert replay.entry_digest == first.entry_digest
    assert len(coordinator.validate_manifest()["entries"]) == 1


def test_manifest_tampering_fails_closed(tmp_path: Path):
    coordinator = FileEventOrdinalCoordinator(
        run_id="f1-test",
        directory=tmp_path,
        trigger_ordinal=4,
        expected_event_count=8,
    )
    coordinator.claim({"capture_id": "capture-a", "root_id": "root-a"})
    manifest = json.loads(coordinator.manifest_path.read_text(encoding="utf-8"))
    manifest["entries"][0]["ordinal"] = 2
    coordinator.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    with pytest.raises(EventOrdinalError, match="manifest digest mismatch"):
        coordinator.validate_manifest()
