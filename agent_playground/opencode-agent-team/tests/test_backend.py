import threading
from unittest.mock import Mock, patch

import pytest
import requests

from opencode_agent_team.backend import BackendLifecycle


def test_ours_opens_once_attaches_to_every_request_and_closes():
    response = Mock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"session_id": "backend-session"}
    with patch("opencode_agent_team.backend.requests.post", return_value=response) as post:
        lifecycle = BackendLifecycle("ours", "http://backend")
        lifecycle.open("task")
        first = {}
        second = {}
        lifecycle.enrich(first, "opencode-parent")
        lifecycle.enrich(second, "opencode-child")
        lifecycle.close()

    assert first["session_params"] == {"id": "backend-session"}
    assert second["session_params"] == {"id": "backend-session"}
    assert post.call_count == 2
    assert post.call_args_list[0].args[0].endswith("/open_session")
    assert post.call_args_list[1].args[0].endswith("/close_session")


def test_continuum_uses_opencode_session_as_job_id():
    lifecycle = BackendLifecycle("continuum")
    first = {}
    lifecycle.enrich(first, "ses_child")
    assert first["vllm_xargs"] == {"job_id": "ses_child"}

    lifecycle.observe_assistant(
        "ses_child",
        {"tool_calls": [{"function": {"name": "bash", "arguments": "{}"}}]},
    )
    second = {}
    lifecycle.enrich(second, "ses_child")
    assert second["vllm_xargs"] == {"job_id": "ses_child", "last_func_call": "bash"}


def test_ours_application_continuations_get_distinct_stable_sessions():
    responses = []

    def response(session_id):
        value = Mock()
        value.raise_for_status.return_value = None
        value.json.return_value = {"session_id": session_id}
        responses.append(value)
        return value

    with patch(
        "opencode_agent_team.backend.requests.post",
        side_effect=[
            response("backend-parent"),
            response("backend-child"),
            response("closed-parent"),
            response("closed-child"),
        ],
    ) as post:
        lifecycle = BackendLifecycle(
            "ours",
            "http://backend",
            session_scope="application_continuation",
        )
        lifecycle.open("root-task")
        parent_first = {}
        child = {}
        parent_second = {}
        assert lifecycle.enrich(parent_first, "app-parent") == "backend-parent"
        assert lifecycle.enrich(child, "app-child") == "backend-child"
        assert lifecycle.enrich(parent_second, "app-parent") == "backend-parent"

        closed = lifecycle.close_application("app-parent")
        assert closed == "backend-parent"
        assert lifecycle.session_bindings() == {"app-child": "backend-child"}
        with pytest.raises(RuntimeError, match="after continuation terminal"):
            lifecycle.enrich({}, "app-parent")
        lifecycle.close()

    assert parent_first["session_params"] == {"id": "backend-parent"}
    assert parent_second["session_params"] == {"id": "backend-parent"}
    assert child["session_params"] == {"id": "backend-child"}
    assert [call.args[0].rsplit("/", 1)[-1] for call in post.call_args_list] == [
        "open_session",
        "open_session",
        "close_session",
        "close_session",
    ]


def test_application_scope_rejects_missing_or_fixed_identity():
    with pytest.raises(ValueError, match="fixed backend session"):
        BackendLifecycle(
            "ours",
            "http://backend",
            session_id="shared",
            session_scope="application_continuation",
        )

    lifecycle = BackendLifecycle(
        "ours",
        "http://backend",
        session_scope="application_continuation",
    )
    lifecycle.open("root-task")
    with pytest.raises(RuntimeError, match="requires X-Session-Id"):
        lifecycle.enrich({}, None)


def _response(payload=None):
    value = Mock()
    value.raise_for_status.return_value = None
    value.json.return_value = payload or {}
    return value


def test_thunderagent_composes_program_and_continuation_session_lifecycles():
    with patch(
        "opencode_agent_team.backend.requests.post",
        side_effect=[
            _response({"session_id": "backend-parent"}),
            _response({"session_id": "backend-child"}),
            _response(),
            _response(),
            _response({"released": True}),
        ],
    ) as post:
        lifecycle = BackendLifecycle(
            "thunderagent",
            admin_url="http://thunderagent",
            session_admin_url="http://sglang",
            session_scope="application_continuation",
        )
        lifecycle.open("root-task")
        parent = {}
        child = {}
        assert lifecycle.enrich(parent, "app-parent") == "backend-parent"
        assert lifecycle.enrich(child, "app-child") == "backend-child"
        assert lifecycle.enrich({}, "app-parent") == "backend-parent"
        lifecycle.close_application("app-parent")
        lifecycle.close()

    assert parent["program_id"] == lifecycle.program_id
    assert child["program_id"] == lifecycle.program_id
    assert parent["session_params"] == {"id": "backend-parent"}
    assert child["session_params"] == {"id": "backend-child"}
    assert [call.args[0] for call in post.call_args_list] == [
        "http://sglang/open_session",
        "http://sglang/open_session",
        "http://sglang/close_session",
        "http://sglang/close_session",
        "http://thunderagent/programs/release",
    ]


def test_strict_continuation_close_keeps_binding_until_remote_ack():
    lifecycle = BackendLifecycle(
        "thunderagent",
        admin_url="http://thunderagent",
        session_admin_url="http://sglang",
        session_scope="application_continuation",
    )
    lifecycle.open("root-task")
    with patch(
        "opencode_agent_team.backend.requests.post",
        side_effect=[
            _response({"session_id": "backend-parent"}),
            requests.ConnectionError("close failed"),
            _response(),
        ],
    ):
        lifecycle.enrich({}, "app-parent")
        with pytest.raises(requests.ConnectionError, match="close failed"):
            lifecycle.close_application("app-parent")
        assert lifecycle.session_bindings() == {"app-parent": "backend-parent"}
        retry = {}
        assert lifecycle.enrich(retry, "app-parent") == "backend-parent"
        assert retry["session_params"] == {"id": "backend-parent"}
        lifecycle.close_application("app-parent")
        assert lifecycle.session_bindings() == {}
        with pytest.raises(RuntimeError, match="after continuation terminal"):
            lifecycle.enrich({}, "app-parent")


def test_continuation_close_waits_for_an_already_acquired_request():
    lifecycle = BackendLifecycle(
        "ours",
        "http://backend",
        session_scope="application_continuation",
    )
    lifecycle.open("root-task")
    with patch(
        "opencode_agent_team.backend.requests.post",
        side_effect=[
            _response({"session_id": "backend-child"}),
            _response(),
        ],
    ) as post:
        body = {}
        assert lifecycle.begin_request(body, "app-child") == "backend-child"
        assert body["session_params"] == {"id": "backend-child"}

        result: list[str] = []
        closer = threading.Thread(
            target=lambda: result.append(lifecycle.close_application("app-child"))
        )
        closer.start()
        with lifecycle._session_condition:
            assert lifecycle._session_condition.wait_for(
                lambda: "app-child" in lifecycle._closing_applications,
                timeout=1,
            )
        assert closer.is_alive()
        assert post.call_count == 1
        with pytest.raises(RuntimeError, match="raced with continuation terminal"):
            lifecycle.begin_request({}, "app-child")

        lifecycle.finish_request("app-child")
        closer.join(timeout=1)

    assert not closer.is_alive()
    assert result == ["backend-child"]
    assert post.call_count == 2
    assert lifecycle.session_bindings() == {}


def test_task_final_cleanup_releases_program_after_session_close_failure():
    lifecycle = BackendLifecycle(
        "thunderagent",
        admin_url="http://thunderagent",
        session_admin_url="http://sglang",
        session_scope="application_continuation",
    )
    lifecycle.open("root-task")
    with patch(
        "opencode_agent_team.backend.requests.post",
        side_effect=[
            _response({"session_id": "backend-parent"}),
            requests.ConnectionError("close failed"),
            _response({"released": True}),
        ],
    ) as post:
        lifecycle.enrich({}, "app-parent")
        lifecycle.close()

    assert lifecycle.session_bindings() == {"app-parent": "backend-parent"}
    assert [call.args[0] for call in post.call_args_list] == [
        "http://sglang/open_session",
        "http://sglang/close_session",
        "http://thunderagent/programs/release",
    ]


def test_concurrent_roots_never_share_backend_session_state():
    first = BackendLifecycle(
        "thunderagent",
        admin_url="http://thunderagent",
        session_admin_url="http://sglang",
        session_scope="application_continuation",
    )
    second = BackendLifecycle(
        "thunderagent",
        admin_url="http://thunderagent",
        session_admin_url="http://sglang",
        session_scope="application_continuation",
    )
    first.open("root-a")
    second.open("root-b")
    with patch(
        "opencode_agent_team.backend.requests.post",
        side_effect=[
            _response({"session_id": "backend-a"}),
            _response({"session_id": "backend-b"}),
        ],
    ):
        first_body = {}
        second_body = {}
        first.enrich(first_body, "same-application-label")
        second.enrich(second_body, "same-application-label")

    assert first.program_id != second.program_id
    assert first_body["session_params"] == {"id": "backend-a"}
    assert second_body["session_params"] == {"id": "backend-b"}


def test_thunderagent_continuation_scope_requires_direct_session_control_plane():
    with pytest.raises(ValueError, match="session_admin_url"):
        BackendLifecycle(
            "thunderagent",
            admin_url="http://thunderagent",
            session_scope="application_continuation",
        )
