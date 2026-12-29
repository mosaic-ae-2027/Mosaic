import httpx
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from opencode_agent_team.thunderagent_server import (
    _configure_upstream_timeout,
    _install_runtime_config_route,
    _module_route_exports,
    _parser,
    _runtime_timeout_snapshot,
)


def _required_args() -> list[str]:
    return ["--port", "8010", "--backends", "http://127.0.0.1:8000"]


def test_upstream_timeout_defaults_to_task_scale() -> None:
    args = _parser().parse_args(_required_args())

    assert args.upstream_timeout == 14_400.0


def test_upstream_timeout_is_explicitly_configurable() -> None:
    args = _parser().parse_args([*_required_args(), "--upstream-timeout", "7200"])

    assert args.upstream_timeout == 7200.0


def test_upstream_timeout_rejects_nonpositive_values() -> None:
    with pytest.raises(SystemExit):
        _parser().parse_args([*_required_args(), "--upstream-timeout", "0"])


def test_upstream_timeout_updates_existing_router_client_without_replacing_it() -> None:
    class Router:
        client = httpx.AsyncClient(timeout=900.0)

    router = Router()
    original = router.client

    try:
        snapshot = _configure_upstream_timeout(router, httpx, 14_400.0)
    finally:
        import asyncio

        asyncio.run(router.client.aclose())

    assert router.client is original
    assert router.client.timeout.read == 14_400.0
    assert router.client.timeout.connect == 14_400.0
    assert snapshot["request_timeout_extension"] == {
        "connect": 14_400.0,
        "read": 14_400.0,
        "write": 14_400.0,
        "pool": 14_400.0,
    }
    assert snapshot["valid"] is True


def test_module_route_exports_selects_actual_legacy_router() -> None:
    app = object()
    router = object()
    module = type("LegacyModule", (), {"app": app, "router": router})()

    exports = _module_route_exports(module)

    assert exports["binding_kind"] == "module_level_app_router"
    assert exports["app"] is app
    assert exports["router"] is router


def test_module_route_exports_prefers_register_routes_api() -> None:
    def register_routes(*_args) -> None:
        return None

    module = type(
        "ModernModule",
        (),
        {"register_routes": staticmethod(register_routes), "app": object(), "router": object()},
    )()

    exports = _module_route_exports(module)

    assert exports["binding_kind"] == "register_routes"
    assert exports["register_routes"] is register_routes


def test_runtime_snapshot_detects_route_bound_timeout_drift() -> None:
    class Router:
        client = httpx.AsyncClient(timeout=900.0)

    try:
        snapshot = _runtime_timeout_snapshot(Router(), 14_400.0, binding_kind="module_level_app_router")
    finally:
        import asyncio

        asyncio.run(Router.client.aclose())

    assert snapshot["valid"] is False
    assert snapshot["client_timeout"]["read"] == 900.0
    assert snapshot["request_timeout_extension"]["read"] == 900.0


def test_runtime_config_route_returns_verified_binding() -> None:
    class Router:
        client = httpx.AsyncClient(timeout=14_400.0)

    app = FastAPI()
    _install_runtime_config_route(
        app,
        Router(),
        14_400.0,
        binding_kind="module_level_app_router",
        json_response_type=__import__("fastapi.responses", fromlist=["JSONResponse"]).JSONResponse,
    )
    try:
        response = TestClient(app).get("/launcher/runtime-config")
    finally:
        import asyncio

        asyncio.run(Router.client.aclose())

    assert response.status_code == 200
    assert response.json()["valid"] is True
    assert response.json()["binding_kind"] == "module_level_app_router"
