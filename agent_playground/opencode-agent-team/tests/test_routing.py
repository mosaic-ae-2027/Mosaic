import json

import pytest

from opencode_agent_team.routing import load_endpoint_routing


def test_endpoint_config_maps_roles_and_models(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": {
                    "lead": {
                        "base_url": "http://lead:8000/v1",
                        "backend": "thunderagent",
                        "admin_url": "http://lead:8000",
                        "session_admin_url": "http://lead-sglang:8000",
                        "session_scope": "application_continuation",
                        "wire_backend": "sglang",
                    },
                    "sub": {"base_url": "http://sub:8000/v1", "backend": "vllm"},
                    "ours": {
                        "base_url": "http://ours:8000/v1",
                        "backend": "ours",
                        "admin_url": "http://ours:8000",
                        "session_scope": "application_continuation",
                        "component_id": "qwen4-engine",
                    },
                },
                "roles": {"swe-lead": "lead"},
                "models": {"sub-model": "sub"},
            }
        )
    )

    routing = load_endpoint_routing(path)

    assert routing.roles == {"swe-lead": "lead"}
    assert routing.models == {"sub-model": "sub"}
    assert routing.endpoints["lead"].backend_kind == "thunderagent"
    assert routing.endpoints["lead"].wire_backend == "sglang"
    assert routing.endpoints["lead"].session_admin_url == "http://lead-sglang:8000"
    assert routing.endpoints["lead"].lifecycle().session_admin_url == (
        "http://lead-sglang:8000"
    )
    assert routing.endpoints["ours"].session_scope == "application_continuation"
    assert routing.endpoints["ours"].component_id == "qwen4-engine"
    assert routing.endpoints["ours"].lifecycle().session_scope == (
        "application_continuation"
    )


def test_endpoint_config_rejects_missing_route(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": {"lead": {"base_url": "http://lead/v1"}},
                "roles": {"swe-lead": "missing"},
            }
        )
    )

    with pytest.raises(ValueError, match="missing endpoints"):
        load_endpoint_routing(path)


def test_without_program_semantics_preserves_routes_but_removes_sessions(tmp_path):
    path = tmp_path / "endpoints.json"
    path.write_text(
        json.dumps(
            {
                "endpoints": {
                    "main": {
                        "base_url": "http://127.0.0.1:8000/v1",
                        "backend": "ours",
                        "admin_url": "http://127.0.0.1:8000",
                        "session_scope": "application_continuation",
                        "component_id": "parent",
                        "wire_backend": "sglang",
                    }
                },
                "roles": {"swe-lead": "main"},
            }
        )
    )

    routing = load_endpoint_routing(path).without_program_semantics()

    endpoint = routing.endpoints["main"]
    assert routing.roles == {"swe-lead": "main"}
    assert endpoint.base_url == "http://127.0.0.1:8000/v1"
    assert endpoint.wire_backend == "sglang"
    assert endpoint.backend_kind == "sglang"
    assert endpoint.session_scope == "task"
    assert endpoint.admin_url is None
    assert endpoint.component_id is None
