from __future__ import annotations

import argparse
import importlib
import json
import math
import sys
from typing import Any


_TIMEOUT_FIELDS = ("connect", "read", "write", "pool")


def _positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be positive")
    return parsed


def _timeout_mapping(timeout: object) -> dict[str, float | None]:
    return {field: getattr(timeout, field, None) for field in _TIMEOUT_FIELDS}


def _runtime_timeout_snapshot(
    router: object,
    timeout_s: float,
    *,
    binding_kind: str,
) -> dict[str, Any]:
    """Read the timeout from the client used by ThunderAgent's route closure."""

    client = getattr(router, "client", None)
    if client is None or not callable(getattr(client, "build_request", None)):
        return {
            "binding_kind": binding_kind,
            "expected_upstream_timeout_s": timeout_s,
            "client_timeout": None,
            "request_timeout_extension": None,
            "valid": False,
            "error": "route-bound router has no HTTP client with build_request",
        }
    client_timeout = _timeout_mapping(getattr(client, "timeout", None))
    request = client.build_request("POST", "http://127.0.0.1/__launcher_timeout_probe__")
    request_timeout = dict(request.extensions.get("timeout") or {})

    def matches(value: object) -> bool:
        return isinstance(value, (int, float)) and math.isclose(float(value), timeout_s, rel_tol=0.0, abs_tol=1e-9)

    valid = all(matches(client_timeout.get(field)) for field in _TIMEOUT_FIELDS)
    valid = valid and all(matches(request_timeout.get(field)) for field in _TIMEOUT_FIELDS)
    return {
        "binding_kind": binding_kind,
        "expected_upstream_timeout_s": timeout_s,
        "client_timeout": client_timeout,
        "request_timeout_extension": request_timeout,
        "valid": valid,
    }


def _configure_upstream_timeout(
    router: object,
    httpx_module: object,
    timeout_s: float,
    *,
    binding_kind: str = "unknown",
) -> dict[str, Any]:
    """Align ThunderAgent's backend wait with the enclosing task deadline.

    ThunderAgent currently constructs its client with a fixed 900-second
    timeout.  Under W32, a valid SGLang request can spend longer than that in
    the backend queue.  Replacing only the timeout preserves the router's
    connection pool and scheduling behavior.
    """

    client = getattr(router, "client", None)
    timeout_type = getattr(httpx_module, "Timeout", None)
    if client is None or timeout_type is None:
        raise RuntimeError("ThunderAgent router does not expose a configurable HTTP client")
    client.timeout = timeout_type(timeout_s)
    snapshot = _runtime_timeout_snapshot(router, timeout_s, binding_kind=binding_kind)
    if not snapshot["valid"]:
        raise RuntimeError(
            "ThunderAgent route-bound HTTP timeout verification failed: " + json.dumps(snapshot, sort_keys=True)
        )
    return snapshot


def _module_route_exports(module: object) -> dict[str, Any]:
    """Select one coherent ThunderAgent application API without import fallback."""

    register_routes = getattr(module, "register_routes", None)
    if callable(register_routes):
        return {
            "binding_kind": "register_routes",
            "register_routes": register_routes,
            "app": None,
            "router": None,
        }
    app = getattr(module, "app", None)
    router = getattr(module, "router", None)
    if app is None or router is None:
        raise RuntimeError("ThunderAgent.app exposes neither register_routes nor a module-level app/router pair")
    return {
        "binding_kind": "module_level_app_router",
        "register_routes": None,
        "app": app,
        "router": router,
    }


def _install_runtime_config_route(
    app: object,
    router: object,
    timeout_s: float,
    *,
    binding_kind: str,
    json_response_type: object,
) -> None:
    path = "/launcher/runtime-config"
    if any(getattr(route, "path", None) == path for route in getattr(app, "routes", [])):
        raise RuntimeError(f"ThunderAgent app already defines {path}")

    async def runtime_config() -> object:
        payload = _runtime_timeout_snapshot(router, timeout_s, binding_kind=binding_kind)
        return json_response_type(
            payload,
            status_code=200 if payload["valid"] else 503,
        )

    app.add_api_route(path, runtime_config, methods=["GET"])


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Start ThunderAgent after applying router configuration.")
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--log-level", default="info")
    parser.add_argument("--backends", required=True)
    parser.add_argument("--router", choices=("default", "tr"), default="tr")
    parser.add_argument("--backend-type", choices=("vllm", "sglang", "skyrl"), default="vllm")
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--profile-dir", default="/tmp/thunderagent_profiles")
    parser.add_argument("--metrics", action="store_true")
    parser.add_argument("--metrics-interval", type=float, default=5.0)
    parser.add_argument("--scheduler-interval", type=float, default=5.0)
    parser.add_argument("--acting-token-weight", type=float, default=1.0)
    parser.add_argument("--use-acting-token-decay", action="store_true")
    parser.add_argument(
        "--upstream-timeout",
        type=_positive_float,
        default=14_400.0,
        help="seconds to wait for one backend inference response",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        import httpx
        import uvicorn
        from fastapi import FastAPI
        from fastapi.responses import JSONResponse
        from ThunderAgent.config import Config, set_config
        from ThunderAgent.scheduler import MultiBackendRouter
    except ImportError as exc:
        raise SystemExit(f"ThunderAgent server dependencies are unavailable: {exc}") from exc

    backends = [item.strip() for item in args.backends.split(",") if item.strip()]
    config = Config(
        backends=backends,
        router_mode=args.router,
        backend_type=args.backend_type,
        profile_enabled=args.profile,
        profile_dir=args.profile_dir,
        metrics_enabled=args.metrics,
        metrics_interval=args.metrics_interval,
        scheduler_interval=args.scheduler_interval,
        acting_token_weight=args.acting_token_weight,
        use_acting_token_decay=args.use_acting_token_decay,
    )
    set_config(config)

    try:
        app_module = importlib.import_module("ThunderAgent.app")
        exports = _module_route_exports(app_module)
    except (ImportError, RuntimeError) as exc:
        raise SystemExit(f"ThunderAgent server app is unavailable: {exc}") from exc

    binding_kind = str(exports["binding_kind"])
    if binding_kind == "module_level_app_router":
        # Current ThunderAgent binds every route to this module-level router.
        # Configuring a second router would leave the real 900-second client
        # untouched, so select and verify the object captured by the routes.
        app = exports["app"]
        router = exports["router"]
    else:
        router = MultiBackendRouter(
            backends,
            profile_enabled=args.profile,
            scheduling_enabled=args.router == "tr",
            scheduler_interval=args.scheduler_interval,
            backend_type=args.backend_type,
            acting_token_weight=args.acting_token_weight,
            use_acting_token_decay=args.use_acting_token_decay,
        )
        app = FastAPI(title="ThunderAgent - OpenCode launcher")

        @app.on_event("startup")
        async def startup() -> None:
            await router.start()

        @app.on_event("shutdown")
        async def shutdown() -> None:
            await router.stop()

        exports["register_routes"](app, router, config)

    startup_snapshot = _configure_upstream_timeout(
        router,
        httpx,
        args.upstream_timeout,
        binding_kind=binding_kind,
    )
    _install_runtime_config_route(
        app,
        router,
        args.upstream_timeout,
        binding_kind=binding_kind,
        json_response_type=JSONResponse,
    )
    print(
        "[launcher] verified ThunderAgent route binding " + json.dumps(startup_snapshot, sort_keys=True),
        flush=True,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
    return 0


if __name__ == "__main__":
    sys.exit(main())
