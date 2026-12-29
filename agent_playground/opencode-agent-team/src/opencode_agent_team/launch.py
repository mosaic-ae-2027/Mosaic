from __future__ import annotations

import argparse
import contextlib
import json
import os
import signal
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import requests

from .network import ensure_local_no_proxy


@dataclass(frozen=True)
class ServicePlan:
    name: str
    command: list[str]
    health_url: str
    log_path: Path
    env: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True)
class LaunchPlan:
    services: list[ServicePlan]
    endpoint_config: dict[str, Any]
    role_models: dict[str, str]


def _root_url(host: str, port: int) -> str:
    return f"http://{host}:{port}"


def _expanded(value: str) -> str:
    return os.path.expanduser(os.path.expandvars(value))


def _string_list(value: Any, name: str) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list) or not all(isinstance(item, (str, int, float)) for item in value):
        raise TypeError(f"{name} must be a JSON array of strings")
    return [_expanded(str(item)) for item in value]


def _engine_command(name: str, engine: dict[str, Any], host: str, port: int) -> list[str]:
    if engine.get("start") is False:
        return []
    explicit = _string_list(engine.get("command"), f"engine {name!r} command")
    if explicit:
        return explicit
    kind = str(engine.get("kind", "external"))
    model = engine.get("model")
    if kind == "external":
        return []
    if not isinstance(model, str) or not model:
        raise ValueError(f"engine {name!r} requires model when no explicit command is supplied")
    served = str(engine.get("served_model_name") or model)
    tp = int(engine.get("tensor_parallel_size", 1))
    extra_args = _string_list(engine.get("extra_args"), f"engine {name!r} extra_args")
    if kind == "sglang":
        python = str(engine.get("python", sys.executable))
        return [
            python,
            "-m",
            "sglang.launch_server",
            "--model-path",
            _expanded(model),
            "--served-model-name",
            served,
            "--host",
            host,
            "--port",
            str(port),
            "--tp-size",
            str(tp),
            *extra_args,
        ]
    if kind == "vllm":
        executable = str(engine.get("executable", "vllm"))
        return [
            executable,
            "serve",
            _expanded(model),
            "--served-model-name",
            served,
            "--host",
            host,
            "--port",
            str(port),
            "--tensor-parallel-size",
            str(tp),
            *extra_args,
        ]
    raise ValueError(
        f"engine {name!r} kind {kind!r} needs an explicit command; automatic commands support sglang/vllm"
    )


def _backend_kind(engine_kind: str) -> str:
    return {
        "external": "openai",
        "sglang": "sglang",
        "vllm": "vllm",
        "continuum": "continuum",
        "ours": "ours",
    }.get(engine_kind, engine_kind)


def _wire_backend(engine_kind: str) -> str | None:
    return {
        "sglang": "sglang",
        "ours": "sglang",
        "vllm": "vllm",
        "continuum": "continuum",
    }.get(engine_kind)


def build_launch_plan(
    config: dict[str, Any],
    config_dir: Path,
    *,
    thunderagent_enabled: bool | None = None,
    thunderagent_python: str | None = None,
) -> LaunchPlan:
    raw_engines = config.get("engines")
    if not isinstance(raw_engines, dict) or not raw_engines:
        raise ValueError("launcher config requires a non-empty 'engines' object")
    raw_roles = config.get("roles")
    if not isinstance(raw_roles, dict) or not raw_roles:
        raise ValueError("launcher config requires a non-empty 'roles' object")
    log_dir_value = _expanded(str(config.get("log_dir", "logs/opencode-agent-team")))
    log_dir = Path(log_dir_value)
    if not log_dir.is_absolute():
        log_dir = config_dir / log_dir

    services: list[ServicePlan] = []
    endpoints: dict[str, dict[str, Any]] = {}
    engine_models: dict[str, str] = {}
    for name, raw in raw_engines.items():
        if not isinstance(raw, dict):
            raise TypeError(f"engine {name!r} must be a JSON object")
        engine = dict(raw)
        kind = str(engine.get("kind", "external"))
        host = str(engine.get("host", "127.0.0.1"))
        port = int(engine.get("port", 8000))
        root_url = str(engine.get("root_url") or _root_url(host, port)).rstrip("/")
        base_url = _expanded(str(engine.get("base_url") or f"{root_url}/v1")).rstrip("/")
        model = _expanded(str(engine.get("served_model_name") or engine.get("model") or name))
        engine_models[str(name)] = model
        command = _engine_command(str(name), engine, host, port)
        engine_env = {str(key): _expanded(str(value)) for key, value in (engine.get("env") or {}).items()}
        gpu_ids = engine.get("gpu_ids")
        if gpu_ids is not None:
            if isinstance(gpu_ids, list):
                engine_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(item) for item in gpu_ids)
            else:
                engine_env["CUDA_VISIBLE_DEVICES"] = str(gpu_ids)
        if command:
            services.append(
                ServicePlan(
                    name=f"engine-{name}",
                    command=command,
                    health_url=str(engine.get("health_url") or f"{root_url}/health"),
                    log_path=log_dir / f"engine-{name}.log",
                    env=engine_env,
                )
            )
        elif bool(engine.get("check_health", False)):
            services.append(
                ServicePlan(
                    name=f"external-{name}",
                    command=[],
                    health_url=str(engine.get("health_url") or f"{root_url}/health"),
                    log_path=log_dir / f"external-{name}.log",
                )
            )

        endpoint: dict[str, Any] = {
            "base_url": base_url,
            "backend": str(engine.get("backend") or _backend_kind(kind)),
        }
        admin_url = engine.get("admin_url")
        if admin_url:
            endpoint["admin_url"] = str(admin_url)
        session_admin_url = engine.get("session_admin_url")
        if session_admin_url:
            endpoint["session_admin_url"] = str(session_admin_url)
        if engine.get("session_scope"):
            endpoint["session_scope"] = str(engine["session_scope"])
        if engine.get("component_id"):
            endpoint["component_id"] = str(engine["component_id"])
        wire_backend = engine.get("wire_backend") or _wire_backend(kind)
        if wire_backend:
            endpoint["wire_backend"] = str(wire_backend)
        if engine.get("extra_body"):
            endpoint["extra_body"] = engine["extra_body"]

        thunder = engine.get("thunderagent") or {}
        if not isinstance(thunder, dict):
            raise TypeError(f"engine {name!r} thunderagent must be a JSON object")
        use_thunderagent = bool(thunder.get("enabled"))
        if thunderagent_enabled is not None:
            use_thunderagent = thunderagent_enabled
        if use_thunderagent:
            if kind not in {"sglang", "vllm", "continuum"}:
                raise ValueError(f"ThunderAgent cannot infer backend type for engine {name!r} kind {kind!r}")
            ta_host = str(thunder.get("host", host))
            ta_port = int(thunder.get("port", port + 1000))
            ta_root = str(thunder.get("root_url") or _root_url(ta_host, ta_port)).rstrip("/")
            raw_backends = thunder.get("backends")
            if raw_backends is None:
                backends = [root_url]
            elif isinstance(raw_backends, list):
                backends = [str(item).rstrip("/") for item in raw_backends]
            else:
                raise TypeError(f"engine {name!r} thunderagent.backends must be an array")
            backend_type = str(
                thunder.get("backend_type") or ("sglang" if kind == "sglang" else "vllm")
            )
            if engine.get("session_scope") == "application_continuation" and backend_type != "sglang":
                raise ValueError(
                    f"engine {name!r} continuation sessions require a wrapped SGLang backend"
                )
            ta_python = str(thunderagent_python or thunder.get("python", sys.executable))
            profile_dir = Path(
                _expanded(str(thunder.get("profile_dir") or (log_dir / f"thunderagent-{name}-profile")))
            )
            if not profile_dir.is_absolute():
                profile_dir = config_dir / profile_dir
            ta_command = _string_list(thunder.get("command"), f"engine {name!r} thunderagent.command")
            if not ta_command:
                ta_command = [
                    ta_python,
                    str(Path(__file__).with_name("thunderagent_server.py").resolve()),
                    "--backend-type",
                    backend_type,
                    "--backends",
                    ",".join(backends),
                    "--port",
                    str(ta_port),
                    "--metrics",
                    "--profile",
                    "--profile-dir",
                    str(profile_dir),
                    *_string_list(thunder.get("extra_args"), f"engine {name!r} thunderagent.extra_args"),
                ]
            services.append(
                ServicePlan(
                    name=f"thunderagent-{name}",
                    command=ta_command,
                    health_url=str(thunder.get("health_url") or f"{ta_root}/health"),
                    log_path=log_dir / f"thunderagent-{name}.log",
                    env={str(key): str(value) for key, value in (thunder.get("env") or {}).items()},
                )
            )
            endpoint = {
                "base_url": f"{ta_root}/v1",
                "backend": "thunderagent",
                "admin_url": ta_root,
                "wire_backend": "sglang" if backend_type == "sglang" else "vllm",
            }
            # ThunderAgent owns program accounting/release, while the wrapped
            # SGLang endpoint owns continuation sessions.  Preserve both
            # control planes instead of overloading one admin URL.
            if engine.get("session_scope"):
                endpoint["session_scope"] = str(engine["session_scope"])
                endpoint["session_admin_url"] = str(
                    engine.get("session_admin_url") or root_url
                )
            if engine.get("component_id"):
                endpoint["component_id"] = str(engine["component_id"])
            if engine.get("extra_body"):
                endpoint["extra_body"] = engine["extra_body"]

        # Slack-Aware Request Arbitration (Prism §6.2). Mirrors the ThunderAgent
        # pattern: launch kvcached's `kvarbiter` as a standalone OpenAI-compatible
        # proxy in front of this endpoint and route inference through it. The
        # arbiter is transparent, so only base_url (the inference path) is
        # rewritten — admin_url/backend/wire_backend keep pointing at the real
        # backend, which lets the arbiter compose on top of ThunderAgent while
        # ThunderAgent's program/session accounting continues to reach it
        # directly.
        arbiter = engine.get("arbiter") or {}
        if not isinstance(arbiter, dict):
            raise TypeError(f"engine {name!r} arbiter must be a JSON object")
        if bool(arbiter.get("enabled")):
            arb_host = str(arbiter.get("host", host))
            arb_port = int(arbiter.get("port", port + 2000))
            arb_root = str(arbiter.get("root_url") or _root_url(arb_host, arb_port)).rstrip("/")
            raw_backends = arbiter.get("backends")
            if raw_backends is None:
                # Front whatever this endpoint currently targets (raw engine or
                # ThunderAgent if it was enabled above).
                backends = [str(endpoint["base_url"]).rstrip("/")]
            elif isinstance(raw_backends, list):
                backends = [str(item).rstrip("/") for item in raw_backends]
            else:
                raise TypeError(f"engine {name!r} arbiter.backends must be an array")
            gpu_key = str(arbiter.get("gpu_key") or name)
            arb_command = _string_list(arbiter.get("command"), f"engine {name!r} arbiter.command")
            if not arb_command:
                executable = _string_list(
                    arbiter.get("executable"), f"engine {name!r} arbiter.executable"
                ) or [shutil.which("kvarbiter") or "kvarbiter"]
                arb_command = [
                    *executable,
                    "--host",
                    arb_host,
                    "--port",
                    str(arb_port),
                    "--backends",
                    ",".join(backends),
                    "--gpu-key",
                    gpu_key,
                ]
                arb_config = arbiter.get("config")
                if arb_config:
                    cfg_path = Path(_expanded(str(arb_config)))
                    if not cfg_path.is_absolute():
                        cfg_path = config_dir / cfg_path
                    arb_command += ["--config", str(cfg_path)]
                arb_command += _string_list(
                    arbiter.get("extra_args"), f"engine {name!r} arbiter.extra_args"
                )
            services.append(
                ServicePlan(
                    name=f"arbiter-{name}",
                    command=arb_command,
                    health_url=str(arbiter.get("health_url") or f"{arb_root}/health"),
                    log_path=log_dir / f"arbiter-{name}.log",
                    env={str(key): str(value) for key, value in (arbiter.get("env") or {}).items()},
                )
            )
            # Route inference through the arbiter; leave every other control
            # plane (admin/session) pointing at the real backend.
            endpoint = {**endpoint, "base_url": f"{arb_root}/v1"}
        endpoints[str(name)] = endpoint

    # Shared per-GPU arbiters (Prism §6.2): a top-level "arbiters" section defines
    # one kvarbiter fronting SEVERAL engines that are co-located on the same GPU,
    # so all their requests pass through a single slack-aware queue arbitrating
    # that GPU's memory pool. Each fronted engine's inference endpoint is rewritten
    # to the arbiter, which routes by model (model=url backends).
    raw_arbiters = config.get("arbiters") or {}
    if not isinstance(raw_arbiters, dict):
        raise TypeError("launcher config 'arbiters' must be a JSON object")
    for arb_name, raw_arb in raw_arbiters.items():
        if not isinstance(raw_arb, dict):
            raise TypeError(f"arbiter {arb_name!r} must be a JSON object")
        if not bool(raw_arb.get("enabled", True)):
            continue
        arb_engines = raw_arb.get("engines")
        if not isinstance(arb_engines, list) or not arb_engines:
            raise ValueError(f"arbiter {arb_name!r} requires a non-empty 'engines' array")
        unknown = [e for e in arb_engines if str(e) not in endpoints]
        if unknown:
            raise ValueError(f"arbiter {arb_name!r} references unknown engines: {unknown}")
        arb_host = str(raw_arb.get("host", "127.0.0.1"))
        if "port" not in raw_arb:
            raise ValueError(f"arbiter {arb_name!r} requires a 'port'")
        arb_port = int(raw_arb["port"])
        arb_root = str(raw_arb.get("root_url") or _root_url(arb_host, arb_port)).rstrip("/")
        gpu_key = str(raw_arb.get("gpu_key") or arb_name)
        # Build model=url backends from each fronted engine's served model + its
        # current inference endpoint (the real engine URL).
        backends = [
            f"{engine_models[str(e)]}={str(endpoints[str(e)]['base_url']).rstrip('/')}"
            for e in arb_engines
        ]
        arb_command = _string_list(raw_arb.get("command"), f"arbiter {arb_name!r} command")
        if not arb_command:
            executable = _string_list(
                raw_arb.get("executable"), f"arbiter {arb_name!r} executable"
            ) or [shutil.which("kvarbiter") or "kvarbiter"]
            arb_command = [
                *executable,
                "--host",
                arb_host,
                "--port",
                str(arb_port),
                "--gpu-key",
                gpu_key,
                "--backends",
                ",".join(backends),
            ]
            arb_config = raw_arb.get("config")
            if arb_config:
                cfg_path = Path(_expanded(str(arb_config)))
                if not cfg_path.is_absolute():
                    cfg_path = config_dir / cfg_path
                arb_command += ["--config", str(cfg_path)]
            arb_command += _string_list(
                raw_arb.get("extra_args"), f"arbiter {arb_name!r} extra_args"
            )
        services.append(
            ServicePlan(
                name=f"arbiter-{arb_name}",
                command=arb_command,
                health_url=str(raw_arb.get("health_url") or f"{arb_root}/health"),
                log_path=log_dir / f"arbiter-{arb_name}.log",
                env={str(k): str(v) for k, v in (raw_arb.get("env") or {}).items()},
            )
        )
        for e in arb_engines:
            endpoints[str(e)] = {**endpoints[str(e)], "base_url": f"{arb_root}/v1"}

    roles = {str(role): str(engine) for role, engine in raw_roles.items()}
    missing = set(roles.values()) - set(endpoints)
    if missing:
        raise ValueError(f"roles reference missing engines: {sorted(missing)}")
    required_roles = {"swe-lead", "investigator", "patch-planner", "reviewer"}
    absent_roles = required_roles - set(roles)
    if absent_roles:
        raise ValueError(f"launcher config is missing role mappings: {sorted(absent_roles)}")
    return LaunchPlan(
        services=services,
        endpoint_config={"endpoints": endpoints, "roles": roles},
        role_models={role: engine_models[engine] for role, engine in roles.items()},
    )


class ServiceManager:
    def __init__(self, plans: list[ServicePlan], health_timeout: float):
        self.plans = plans
        self.health_timeout = health_timeout
        self.processes: list[tuple[ServicePlan, subprocess.Popen[bytes], Any]] = []

    def start(self) -> None:
        for plan in self.plans:
            if plan.command:
                plan.log_path.parent.mkdir(parents=True, exist_ok=True)
                log = plan.log_path.open("ab")
                env = os.environ.copy()
                env.update(plan.env)
                process = subprocess.Popen(
                    plan.command,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    env=env,
                    start_new_session=True,
                )
                self.processes.append((plan, process, log))
                print(f"[launcher] started {plan.name} pid={process.pid}; log={plan.log_path}", flush=True)
            self._wait_for_health(plan)

    def _wait_for_health(self, plan: ServicePlan) -> None:
        deadline = time.monotonic() + self.health_timeout
        last_error = ""
        while time.monotonic() < deadline:
            for running_plan, process, _ in self.processes:
                if running_plan is plan and process.poll() is not None:
                    raise RuntimeError(
                        f"{plan.name} exited with code {process.returncode}; inspect {plan.log_path}"
                    )
            try:
                response = requests.get(plan.health_url, timeout=2)
                if response.ok:
                    print(f"[launcher] healthy {plan.name}: {plan.health_url}", flush=True)
                    return
                last_error = f"HTTP {response.status_code}"
                # Vanilla SGLang can serve requests and return model metadata
                # while its legacy /health endpoint remains 503.  Accept the
                # same model-info readiness signal used by the static and AME
                # server launchers, but only for the conventional /health URL
                # so arbitrary external services remain fail-closed.
                if plan.health_url.rstrip("/").endswith("/health"):
                    model_info_url = plan.health_url.rstrip("/")[:-len("/health")] + "/get_model_info"
                    info = requests.get(model_info_url, timeout=2)
                    if info.ok:
                        print(f"[launcher] healthy {plan.name}: {model_info_url}", flush=True)
                        return
                    last_error = f"HTTP {response.status_code}; model-info HTTP {info.status_code}"
            except requests.RequestException as exc:
                last_error = str(exc)
            time.sleep(2)
        raise TimeoutError(
            f"{plan.name} did not become healthy within {self.health_timeout}s at {plan.health_url}: {last_error}"
        )

    def close(self) -> None:
        for _, process, _ in reversed(self.processes):
            if process.poll() is None:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGTERM)
        deadline = time.monotonic() + 15
        for _, process, _ in reversed(self.processes):
            remaining = max(0, deadline - time.monotonic())
            with contextlib.suppress(subprocess.TimeoutExpired):
                process.wait(timeout=remaining)
        # The launcher is often a shell whose Python child remains in the same
        # process group.  The shell can exit on SIGTERM while that child and a
        # multiprocessing resource tracker survive.  Sweep every recorded
        # group after the grace period even when its original leader exited.
        for _, process, log in reversed(self.processes):
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGKILL)
            if process.poll() is None:
                with contextlib.suppress(subprocess.TimeoutExpired):
                    process.wait(timeout=5)
            log.close()
        self.processes.clear()


def _run_runner(command: list[str]) -> int:
    process = subprocess.Popen(command, start_new_session=True)
    try:
        return process.wait()
    except KeyboardInterrupt:
        with contextlib.suppress(ProcessLookupError):
            os.killpg(process.pid, signal.SIGINT)
        try:
            return process.wait(timeout=60)
        except subprocess.TimeoutExpired:
            with contextlib.suppress(ProcessLookupError):
                os.killpg(process.pid, signal.SIGTERM)
            try:
                return process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(ProcessLookupError):
                    os.killpg(process.pid, signal.SIGKILL)
                return process.wait()


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Start configured inference engines/ThunderAgent instances and run record or replay."
    )
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--mode", choices=("record", "replay"), default="record")
    parser.add_argument("--replay-trace", type=Path)
    parser.add_argument("--health-timeout", type=float, default=1800)
    parser.add_argument("--keep-services", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    thunderagent_group = parser.add_mutually_exclusive_group()
    thunderagent_group.add_argument(
        "--enable-thunderagent",
        dest="thunderagent_enabled",
        action="store_true",
        default=None,
        help="Enable ThunderAgent for engines that define a thunderagent section.",
    )
    thunderagent_group.add_argument(
        "--disable-thunderagent",
        dest="thunderagent_enabled",
        action="store_false",
        help="Bypass ThunderAgent even when the launcher config enables it.",
    )
    parser.add_argument(
        "--thunderagent-python",
        help="Python executable used to launch ThunderAgent; useful when it is installed in a separate env.",
    )
    parser.add_argument("runner_args", nargs=argparse.REMAINDER)
    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_local_no_proxy()
    args = _parser().parse_args(argv)
    if args.mode == "replay" and not args.replay_trace:
        raise SystemExit("--mode replay requires --replay-trace")
    payload = json.loads(args.config.read_text())
    if not isinstance(payload, dict):
        raise SystemExit(f"{args.config} must contain a JSON object")
    plan = build_launch_plan(
        payload,
        args.config.resolve().parent,
        thunderagent_enabled=args.thunderagent_enabled,
        thunderagent_python=args.thunderagent_python,
    )
    runner_args = list(args.runner_args)
    if runner_args and runner_args[0] == "--":
        runner_args.pop(0)
    if "--endpoint-config" in runner_args:
        raise SystemExit("the launcher generates --endpoint-config; do not pass it in runner arguments")

    route_path = Path(str(payload.get("generated_endpoint_config") or "logs/opencode-agent-team/endpoints.json"))
    if not route_path.is_absolute():
        route_path = args.config.resolve().parent / route_path
    route_path.parent.mkdir(parents=True, exist_ok=True)
    route_path.write_text(json.dumps(plan.endpoint_config, ensure_ascii=False, indent=2))
    role_flags = {
        "swe-lead": "--lead-model",
        "investigator": "--investigator-model",
        "patch-planner": "--planner-model",
        "reviewer": "--reviewer-model",
    }
    generated_args = ["--endpoint-config", str(route_path)]
    for role, flag in role_flags.items():
        generated_args.extend([flag, plan.role_models[role]])
    if args.mode == "replay":
        generated_args.extend(["--replay-trace", str(args.replay_trace)])
    command = [sys.executable, "-m", "opencode_agent_team.cli", *runner_args, *generated_args]
    if args.dry_run:
        print(
            json.dumps(
                {
                    "services": [
                        {
                            "name": item.name,
                            "command": item.command,
                            "health_url": item.health_url,
                            "log_path": str(item.log_path),
                            "env": item.env,
                        }
                        for item in plan.services
                    ],
                    "endpoint_config": str(route_path),
                    "runner_command": command,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0

    manager = ServiceManager(plan.services, args.health_timeout)
    try:
        manager.start()
        return _run_runner(command)
    finally:
        if not args.keep_services:
            manager.close()


if __name__ == "__main__":
    sys.exit(main())
