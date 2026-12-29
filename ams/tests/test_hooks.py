from ams import AMSProgramHooks, ContinuationLeaseCoordinator, SemanticSnapshotPublisher


class Sink:
    def __init__(self) -> None:
        self.rows: list[dict] = []

    def publish(self, **values) -> None:
        self.rows.append(values)


def test_call_hooks_preserve_scope_and_request_lifecycle() -> None:
    state = ContinuationLeaseCoordinator()
    sink = Sink()
    hooks = AMSProgramHooks(state, SemanticSnapshotPublisher(state, sink))

    ordinal = hooks.call_enter(
        root_id="root",
        continuation_id="child",
        component_id="model-b",
        role="worker",
        parent_continuation_id="parent",
    )
    materialized = hooks.scope_bound(
        root_id="root",
        continuation_id="child",
        component_id="model-b",
        scope_id="session-child",
        call_ordinal=ordinal,
    )
    completed = hooks.call_exit(
        root_id="root",
        continuation_id="child",
        call_ordinal=ordinal,
        completed_context_tokens=128,
        must_resume=True,
    )
    hooks.publisher.flush()

    row = hooks.snapshot()["active_lease_table"][0]
    assert materialized["status"] == "ENQUEUED"
    assert completed["status"] == "ENQUEUED"
    assert row["component_id"] == "model-b"
    assert row["backend_session_id"] == "session-child"
    assert row["last_completed_context_tokens"] == 128
    assert row["next_request_obligation"] == "MUST_RESUME_AFTER_TOOL"
    hooks.close()


def test_release_is_committed_only_after_scope_close_confirmation() -> None:
    state = ContinuationLeaseCoordinator()
    hooks = AMSProgramHooks(state)
    ordinal = hooks.call_enter(
        root_id="root",
        continuation_id="child",
        component_id="model-b",
    )
    hooks.scope_bound(
        root_id="root",
        continuation_id="child",
        component_id="model-b",
        scope_id="session-child",
        call_ordinal=ordinal,
    )
    hooks.call_exit(
        root_id="root",
        continuation_id="child",
        call_ordinal=ordinal,
    )

    decision = hooks.continuation_closed(
        root_id="root", continuation_id="child"
    )

    assert decision.scope_release == "CMM_SESSION_CLOSED"
    assert hooks.snapshot()["active_lease_count"] == 0


def test_disabled_hooks_reject_an_active_publisher_config() -> None:
    try:
        AMSProgramHooks.from_config(
            enabled=False, publisher_config_path="publisher.json"
        )
    except ValueError as exc:
        assert "continuation-scoped" in str(exc)
    else:
        raise AssertionError("disabled AMS unexpectedly accepted a publisher")
