import json

import pytest

from ams.journal import (
    APPEND_LATEST_SCHEMA,
    AppendOnlyOnlineSemanticEpochJournal,
    FileOnlineSemanticEpochJournal,
    OnlineSemanticEpochJournalError,
)


def _bindings(*, include_child=False):
    value = {
        "parent": [
            {
                "root_id": "root-1",
                "application_continuation_id": "parent-1",
                "backend_session_id": "scope-parent-1",
            }
        ]
    }
    if include_child:
        value["child"] = [
            {
                "root_id": "root-1",
                "application_continuation_id": "child-1",
                "backend_session_id": "scope-child-1",
            }
        ]
    return value


def _active(component="parent", continuation="parent-1"):
    return [
        {
            "root_id": "root-1",
            "continuation_id": continuation,
            "target_component_id": component,
        }
    ]


def test_publisher_advances_a_hash_chained_full_state_epoch(tmp_path):
    journal = FileOnlineSemanticEpochJournal(
        tmp_path / "semantic.json", run_id="run-1"
    )
    first = journal.publish(
        semantic_generation=3,
        event_id="materialize-parent-1-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    second = journal.publish(
        semantic_generation=4,
        event_id="complete-parent-1-1",
        event_kind="REQUEST_COMPLETED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=[],
    )

    assert (first.sequence, second.sequence) == (1, 2)
    assert second.previous_entry_digest == first.entry_digest
    assert journal.latest().entry_digest == second.entry_digest
    assert "outcome" not in json.dumps(second.to_mapping()).lower()


def test_publisher_is_idempotent_but_rejects_generation_or_payload_drift(tmp_path):
    journal = FileOnlineSemanticEpochJournal(
        tmp_path / "semantic.json", run_id="run-1"
    )
    original = journal.publish(
        semantic_generation=1,
        event_id="event-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    replay = journal.publish(
        semantic_generation=1,
        event_id="event-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    assert replay.entry_digest == original.entry_digest

    with pytest.raises(OnlineSemanticEpochJournalError, match="changed its payload"):
        journal.publish(
            semantic_generation=1,
            event_id="event-1",
            event_kind="REQUEST_COMPLETED",
            resource_scope_bindings=_bindings(),
            proxy_active_requests=[],
        )
    with pytest.raises(OnlineSemanticEpochJournalError, match="did not advance"):
        journal.publish(
            semantic_generation=1,
            event_id="event-2",
            event_kind="REQUEST_COMPLETED",
            resource_scope_bindings=_bindings(),
            proxy_active_requests=[],
        )


def test_active_request_must_be_covered_by_the_same_snapshot_lease_table(tmp_path):
    journal = FileOnlineSemanticEpochJournal(
        tmp_path / "semantic.json", run_id="run-1"
    )
    with pytest.raises(OnlineSemanticEpochJournalError, match="live lease"):
        journal.publish(
            semantic_generation=1,
            event_id="event-1",
            event_kind="REQUEST_MATERIALIZED",
            resource_scope_bindings=_bindings(),
            proxy_active_requests=_active("child", "child-1"),
        )


def test_journal_tampering_fails_closed(tmp_path):
    path = tmp_path / "semantic.json"
    journal = FileOnlineSemanticEpochJournal(path, run_id="run-1")
    journal.publish(
        semantic_generation=1,
        event_id="event-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    value = json.loads(path.read_text())
    value["entries"][0]["event_kind"] = "TAMPERED"
    path.write_text(json.dumps(value), encoding="utf-8")

    with pytest.raises(OnlineSemanticEpochJournalError, match="journal digest"):
        journal.latest()


def test_append_only_journal_keeps_constant_size_latest_and_hash_chained_log(
    tmp_path,
):
    path = tmp_path / "semantic-latest.json"
    journal = AppendOnlyOnlineSemanticEpochJournal(path, run_id="run-1")
    last = None
    for generation in range(1, 101):
        last = journal.publish(
            semantic_generation=generation,
            event_id=f"event-{generation}",
            event_kind="REQUEST_MATERIALIZED",
            resource_scope_bindings=_bindings(),
            proxy_active_requests=_active(),
        )

    pointer = json.loads(path.read_text(encoding="utf-8"))
    lines = journal.log_path.read_text(encoding="utf-8").splitlines()
    assert pointer["schema_version"] == APPEND_LATEST_SCHEMA
    assert "entries" not in pointer
    assert pointer["entry"]["sequence"] == 100
    assert pointer["entry"]["entry_digest"] == last.entry_digest
    assert len(lines) == 100
    assert path.stat().st_size < journal.log_path.stat().st_size / 10

    reopened = AppendOnlyOnlineSemanticEpochJournal(path, run_id="run-1")
    assert reopened.latest().entry_digest == last.entry_digest


def test_append_only_journal_recovers_only_the_durable_tail_after_pointer_lag(
    tmp_path,
):
    path = tmp_path / "semantic-latest.json"
    journal = AppendOnlyOnlineSemanticEpochJournal(path, run_id="run-1")
    first = journal.publish(
        semantic_generation=1,
        event_id="event-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    first_pointer = path.read_text(encoding="utf-8")
    second = journal.publish(
        semantic_generation=2,
        event_id="event-2",
        event_kind="REQUEST_COMPLETED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=[],
    )
    path.write_text(first_pointer, encoding="utf-8")

    recovered = AppendOnlyOnlineSemanticEpochJournal(
        path, run_id="run-1"
    ).latest()

    assert recovered.entry_digest == second.entry_digest
    pointer = json.loads(path.read_text(encoding="utf-8"))
    assert pointer["entry"]["previous_entry_digest"] == first.entry_digest
    assert pointer["entry"]["entry_digest"] == second.entry_digest
    assert pointer["log_size_bytes"] == journal.log_path.stat().st_size


def test_append_only_journal_is_last_event_idempotent_and_fails_closed(tmp_path):
    path = tmp_path / "semantic-latest.json"
    journal = AppendOnlyOnlineSemanticEpochJournal(path, run_id="run-1")
    first = journal.publish(
        semantic_generation=1,
        event_id="event-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    replay = journal.publish(
        semantic_generation=1,
        event_id="event-1",
        event_kind="REQUEST_MATERIALIZED",
        resource_scope_bindings=_bindings(),
        proxy_active_requests=_active(),
    )
    assert replay.entry_digest == first.entry_digest

    with pytest.raises(OnlineSemanticEpochJournalError, match="changed its payload"):
        journal.publish(
            semantic_generation=1,
            event_id="event-1",
            event_kind="REQUEST_COMPLETED",
            resource_scope_bindings=_bindings(),
            proxy_active_requests=[],
        )
    pointer = json.loads(path.read_text(encoding="utf-8"))
    pointer["entry"]["event_kind"] = "TAMPERED"
    path.write_text(json.dumps(pointer), encoding="utf-8")
    with pytest.raises(OnlineSemanticEpochJournalError, match="pointer digest"):
        journal.latest()
