import json
import threading

import pytest

from ams import ContinuationLeaseCoordinator
from ams import (
    SemanticPublisherError,
    SemanticSnapshotPublisher,
    build_publisher_config,
)


def test_publisher_config_contains_only_program_facing_ams_paths(tmp_path):
    config = build_publisher_config(
        run_id="run",
        semantic_journal_path=tmp_path / "journal.json",
        generation_beacon_path=tmp_path / "generation",
        journal_storage="APPEND_ONLY_LATEST_V2",
    )

    assert config["run_id"] == "run"
    assert config["journal_storage"] == "APPEND_ONLY_LATEST_V2"
    assert config["waits_for_cmm"] is False
    assert "gmm" not in str(config).lower()


class Sink:
    def __init__(self):
        self.rows = []

    def publish(self, **values):
        self.rows.append(values)


def _active_coordinator():
    coordinator = ContinuationLeaseCoordinator()
    coordinator.materialize_request(
        root_id="root-1",
        application_id="parent-1",
        component_id="parent",
        application_role="lead",
        parent_application_id=None,
    )
    coordinator.bind(
        root_id="root-1",
        application_id="parent-1",
        component_id="parent",
        backend_session_id="scope-parent-1",
    )
    return coordinator


def test_request_path_only_enqueues_and_background_worker_persists():
    coordinator = _active_coordinator()
    entered = threading.Event()
    release = threading.Event()

    class SlowSink(Sink):
        def publish(self, **values):
            entered.set()
            release.wait(2)
            super().publish(**values)

    sink = SlowSink()
    publisher = SemanticSnapshotPublisher(coordinator, sink)
    result = publisher.publish_transition(
        event_kind="REQUEST_MATERIALIZED",
        source_identity={"root_id": "root-1", "request_ordinal": 1},
    )

    assert result["status"] == "ENQUEUED"
    assert result["waited_for_cmm"] is False
    assert result["waited_for_controller"] is False
    assert entered.wait(1)
    assert sink.rows == []
    release.set()
    publisher.close()
    assert len(sink.rows) == 1


def test_latest_complete_generation_is_published_after_request_completion():
    coordinator = _active_coordinator()
    sink = Sink()
    publisher = SemanticSnapshotPublisher(coordinator, sink)
    first = publisher.publish_transition(
        event_kind="REQUEST_MATERIALIZED",
        source_identity={"root_id": "root-1", "request_ordinal": 1},
    )
    publisher.flush()
    coordinator.complete_request(root_id="root-1", application_id="parent-1")
    second = publisher.publish_transition(
        event_kind="REQUEST_COMPLETED",
        source_identity={"root_id": "root-1", "request_ordinal": 1},
    )
    publisher.close()

    assert first["semantic_generation"] < second["semantic_generation"]
    assert sink.rows[0]["proxy_active_requests"] == [
        {
            "root_id": "root-1",
            "continuation_id": "parent-1",
            "target_component_id": "parent",
        }
    ]
    assert sink.rows[1]["proxy_active_requests"] == []


def test_publisher_preserves_realized_return_sources_for_private_compilation():
    coordinator = _active_coordinator()
    coordinator.materialize_request(
        root_id="root-1",
        application_id="child-1",
        component_id="child",
        application_role="worker",
        parent_application_id="parent-1",
    )
    coordinator.bind(
        root_id="root-1",
        application_id="child-1",
        component_id="child",
        backend_session_id="scope-child-1",
    )
    coordinator.complete_request(root_id="root-1", application_id="child-1")
    coordinator.release_after_close(root_id="root-1", application_id="child-1")
    sink = Sink()
    publisher = SemanticSnapshotPublisher(coordinator, sink)
    publisher.publish_transition(
        event_kind="CHILD_RETURNED",
        source_identity={"root_id": "root-1", "application_id": "child-1"},
    )
    publisher.close()

    parent = sink.rows[0]["resource_scope_bindings"]["parent"][0]
    assert parent["returned_from_component_ids"] == ["child"]


def test_unbound_cross_root_reservation_skips_incomplete_snapshot_without_blocking():
    coordinator = _active_coordinator()
    coordinator.reserve(
        root_id="root-2",
        application_id="child-2",
        component_id="child",
    )
    sink = Sink()
    publisher = SemanticSnapshotPublisher(coordinator, sink)

    skipped = publisher.publish_transition(
        event_kind="REQUEST_MATERIALIZED",
        source_identity={"root_id": "root-1", "request_ordinal": 1},
    )
    coordinator.bind(
        root_id="root-2",
        application_id="child-2",
        component_id="child",
        backend_session_id="scope-child-2",
    )
    published = publisher.publish_transition(
        event_kind="CMM_SCOPE_BOUND",
        source_identity={"root_id": "root-2", "application_id": "child-2"},
    )
    publisher.close()

    assert skipped["status"] == "INCOMPLETE_OPEN_RESERVATION"
    assert published["status"] == "ENQUEUED"
    assert len(sink.rows) == 1
    assert set(sink.rows[0]["resource_scope_bindings"]) == {"child", "parent"}


def test_environment_selects_append_only_latest_journal(tmp_path, monkeypatch):
    config = tmp_path / "publisher.json"
    latest = tmp_path / "semantic-latest.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "ame.opencode-online-semantic-publisher.v1",
                "run_id": "run-1",
                "journal_path": str(latest),
                "generation_beacon_path": str(tmp_path / "generation.beacon"),
                "journal_storage": "APPEND_ONLY_LATEST_V2",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG", str(config)
    )
    publisher = SemanticSnapshotPublisher.from_config_file(
        _active_coordinator(), config
    )
    publisher.publish_transition(
        event_kind="REQUEST_MATERIALIZED",
        source_identity={"root_id": "root-1", "request_ordinal": 1},
    )
    publisher.close()

    pointer = json.loads(latest.read_text(encoding="utf-8"))
    assert pointer["schema_version"] == "ame.online-semantic-epoch-latest.v2"
    assert pointer["entry"]["sequence"] == 1
    assert latest.with_name(f"{latest.name}.entries.jsonl").is_file()


def test_environment_rejects_unknown_journal_storage(tmp_path, monkeypatch):
    config = tmp_path / "publisher.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "ame.opencode-online-semantic-publisher.v1",
                "run_id": "run-1",
                "journal_path": str(tmp_path / "semantic.json"),
                "generation_beacon_path": str(tmp_path / "generation.beacon"),
                "journal_storage": "UNKNOWN",
            }
        ),
        encoding="utf-8",
    )
    monkeypatch.setenv(
        "OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG", str(config)
    )
    with pytest.raises(SemanticPublisherError, match="unsupported"):
        SemanticSnapshotPublisher.from_config_file(_active_coordinator(), config)
