from __future__ import annotations

import json
import math
import os
import re
import shlex
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Self

from ams import AMSProgramHooks

from .admission import FileAdmissionBarrier
from .backend import BackendLifecycle
from .config import TeamConfig, build_opencode_config
from .event_capture import FileEventStateCapture
from .proxy import ProxyRoute, ProxySettings, RecordingProxy, TraceRecorder
from .replay import ReplayController
from .routing import EndpointRouting


def _run(command: list[str], *, check: bool = True, timeout: float | None = None) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(command, check=False, text=True, capture_output=True, timeout=timeout)
    if check and result.returncode:
        raise RuntimeError(
            f"command failed ({result.returncode}): {shlex.join(command)}\n"
            f"stdout: {result.stdout.strip()}\nstderr: {result.stderr.strip()}"
        )
    return result


def expected_image(instance_id: str, namespace: str = "swebench") -> str:
    safe = instance_id.replace("__", "_1776_")
    return f"{namespace}/sweb.eval.x86_64.{safe}:latest"


def _image_exists(name: str) -> bool:
    return _run(["docker", "image", "inspect", name], check=False).returncode == 0


def find_image_archive(instance_id: str, image_dir: str | Path) -> Path:
    root = Path(image_dir)
    forms = [
        f"sweb.eval.x86_64.{instance_id}.tar",
        f"sweb.eval.x86_64.{instance_id.replace('__', '_1776_')}.tar",
        f"{instance_id}.tar",
    ]
    for filename in forms:
        candidate = root / filename
        if candidate.is_file():
            return candidate
    matches = sorted(root.glob(f"*{instance_id}*.tar"))
    if not matches:
        project, number = instance_id.split("__", 1)
        matches = sorted(root.glob(f"*{project}*{number}*.tar"))
    if not matches:
        raise FileNotFoundError(f"no local Docker archive found for {instance_id} under {root}")
    return matches[0]


def ensure_image(instance_id: str, image_dir: str | Path | None, namespace: str = "swebench") -> str:
    target = expected_image(instance_id, namespace)
    if _image_exists(target):
        return target
    if not image_dir:
        raise RuntimeError(f"Docker image {target} is missing; pass --image-dir to load a local archive")
    archive = find_image_archive(instance_id, image_dir)
    loaded = _run(["docker", "load", "-i", str(archive)], timeout=1800)
    image_names = re.findall(r"(?:Loaded image(?: ID)?:)\s*(\S+)", loaded.stdout + loaded.stderr)
    if _image_exists(target):
        return target
    for source in reversed(image_names):
        if _image_exists(source):
            _run(["docker", "tag", source, target])
            return target
    raise RuntimeError(f"loaded {archive}, but could not identify or inspect its image: {loaded.stdout}")


def _docker_container_state(name: str) -> str | None:
    """Return a container's public Docker state, or ``None`` if absent."""

    try:
        result = _run(
            ["docker", "inspect", "--format", "{{.State.Status}}", name],
            check=False,
            # Under a 100-worker replay the nested daemon may queue inspect
            # behind container creation.  Keep reconciliation longer than a
            # normal control-plane request so a client timeout cannot leave
            # an orphaned container behind.
            timeout=float(os.getenv("OPENCODE_DOCKER_INSPECT_TIMEOUT", "90")),
        )
    except (OSError, subprocess.TimeoutExpired):
        return None
    if result.returncode != 0:
        return None
    state = str(getattr(result, "stdout", "") or "").strip().lower()
    return state or None


def _remove_docker_container(name: str) -> None:
    """Best-effort idempotent cleanup of one exact container name."""

    try:
        _run(
            ["docker", "rm", "-f", name],
            check=False,
            timeout=float(os.getenv("OPENCODE_DOCKER_REMOVE_TIMEOUT", "180")),
        )
    except (OSError, subprocess.TimeoutExpired):
        # The workload result retains the original task error.  A cleanup
        # timeout must not mask it or prevent other task finalizers from
        # running.
        return


class DockerTask:
    def __init__(self, image: str, task_id: str):
        suffix = re.sub(r"[^a-zA-Z0-9_.-]", "-", task_id)[-40:]
        self.name = f"opencode-swe-{suffix}-{uuid.uuid4().hex[:8]}"
        self.image = image
        self.started = False

    def __enter__(self) -> Self:
        command = [
            "docker",
            "run",
            "-d",
            "--rm",
            "--name",
            self.name,
            "--add-host",
            "host.docker.internal:host-gateway",
            "--label",
            "opencode-agent-team=true",
        ]
        # Bind every container to the logical workload run when the caller
        # supplies one.  This lets the supervisor reap only its own leaked
        # containers after a client-side timeout or process interruption.
        run_id = os.getenv("OPENCODE_CONTAINER_RUN_ID", "").strip()
        if run_id:
            command.extend(["--label", f"opencode-run-id={run_id}"])
        sweep_id = os.getenv("OPENCODE_CONTAINER_SWEEP_ID", "").strip()
        if sweep_id:
            command.extend(["--label", f"opencode-sweep-id={sweep_id}"])
        # The inference schedulers are pinned by the online Ours launcher.
        # Keep optional agent containers off those cores as well; without a
        # cpuset, Docker can preempt a scheduler even though the controller is
        # pinned to a different set.  Empty means preserve the historical
        # unrestricted behavior for standalone benchmark runs.
        docker_cpuset = os.getenv("OPENCODE_DOCKER_CPUSET", "").strip()
        if docker_cpuset:
            command.extend(["--cpuset-cpus", docker_cpuset])
        command.extend(
            [
                "--entrypoint",
                "sleep",
                self.image,
                "10h",
            ]
        )
        try:
            # ``docker run -d`` still waits for image/container setup on the
            # nested daemon.  With 100 workers this queue can legitimately
            # exceed two minutes even though the container is healthy.  The
            # timeout is therefore a control-plane safety bound, not a task
            # concurrency limit, and is configurable for slower daemons.
            run_timeout = float(os.getenv("OPENCODE_DOCKER_RUN_TIMEOUT", "600"))
            _run(command, timeout=max(30.0, run_timeout))
        except BaseException:
            # ``docker run -d`` can create the container successfully but
            # block before returning its id when the nested daemon is busy.
            # Reconcile by name before declaring failure.  Without this, the
            # timeout path leaves ``sleep 10h`` containers running because
            # ``--rm`` only takes effect after the container stops.
            state = _docker_container_state(self.name)
            if state in {"created", "running", "restarting", "paused"}:
                self.started = True
                return self
            _remove_docker_container(self.name)
            raise
        self.started = True
        return self

    def __exit__(self, *_: object) -> None:
        # Always attempt the exact-name cleanup.  This is intentionally
        # idempotent and also covers a container whose startup command timed
        # out after creation but before ``started`` was set.
        _remove_docker_container(self.name)
        self.started = False

    def copy_in(self, source: str | Path, destination: str) -> None:
        _run(["docker", "cp", str(source), f"{self.name}:{destination}"], timeout=180)

    def exec(self, command: list[str], timeout: float = 120) -> subprocess.CompletedProcess[str]:
        return _run(["docker", "exec", self.name, *command], check=False, timeout=timeout)

    def exec_detached_capture(
        self,
        command: list[str],
        local_output_dir: Path,
        timeout: float,
        env: dict[str, str],
        output_stem: str = "opencode",
        cancel_event: threading.Event | None = None,
        fatal_event: threading.Event | None = None,
        fatal_errors: list[str] | None = None,
    ) -> tuple[int, str, str]:
        token = uuid.uuid4().hex
        prefix = f"/tmp/opencode-run-{token}"
        quoted = " ".join(shlex.quote(part) for part in command)
        # The benchmark Docker daemon runs with a nested mizar/cgroupfs
        # runtime that rejects --cpuset-cpus.  When requested, pin the actual
        # OpenCode process inside the container instead.  The probe validates
        # the CPU set in the image; unsupported images fall back to the normal
        # command rather than failing a workload task.
        inner_cpuset = os.getenv("OPENCODE_INNER_CPUSET", "").strip()
        if inner_cpuset:
            quoted_cpuset = shlex.quote(inner_cpuset)
            quoted = (
                f"if command -v taskset >/dev/null 2>&1 && "
                f"taskset -c {quoted_cpuset} true >/dev/null 2>&1; then "
                f"taskset -c {quoted_cpuset} {quoted}; else {quoted}; fi"
            )
        wrapper = (
            f"set +e; {quoted} >{prefix}.out 2>{prefix}.err; "
            f"rc=$?; printf '%s' \"$rc\" >{prefix}.rc; touch {prefix}.done"
        )
        invocation = ["docker", "exec", "-d"]
        for key, value in env.items():
            invocation.extend(["--env", f"{key}={value}"])
        invocation.extend([self.name, "sh", "-lc", wrapper])
        _run(invocation, timeout=30)
        local_output_dir.mkdir(parents=True, exist_ok=True)
        done_probe = local_output_dir / ".opencode.done"
        # Under a large replay (100 Docker workers), the nested Docker daemon
        # can temporarily serialize ``docker cp`` requests even though the
        # tiny completion marker already exists.  A short fixed timeout then
        # falsely turns healthy tasks into failures and adds another cp storm.
        # Keep both knobs configurable so experiments can tune the control
        # plane without changing agent/model semantics.
        try:
            done_probe_timeout = float(os.getenv("OPENCODE_DONE_PROBE_TIMEOUT", "60"))
        except ValueError:
            done_probe_timeout = 60.0
        try:
            done_probe_interval = float(os.getenv("OPENCODE_DONE_PROBE_INTERVAL", "2"))
        except ValueError:
            done_probe_interval = 2.0
        done_probe_timeout = max(1.0, done_probe_timeout)
        done_probe_interval = max(0.1, done_probe_interval)
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if cancel_event and cancel_event.is_set():
                self.exec(["pkill", "-f", token], timeout=15)
                raise RuntimeError("run cancelled")
            if fatal_event and fatal_event.is_set():
                self.exec(["pkill", "-f", token], timeout=15)
                detail = fatal_errors[-1] if fatal_errors else "unknown proxy error"
                raise RuntimeError(f"fatal proxy error: {detail}")
            done = _run(
                ["docker", "cp", f"{self.name}:{prefix}.done", str(done_probe)],
                check=False,
                timeout=done_probe_timeout,
            )
            if done.returncode == 0:
                break
            time.sleep(done_probe_interval)
        else:
            self.exec(["pkill", "-f", token], timeout=15)
            raise TimeoutError(f"OpenCode exceeded {timeout} seconds")
        done_probe.unlink(missing_ok=True)
        for suffix in ("out", "err", "rc"):
            _run(
                [
                    "docker",
                    "cp",
                    f"{self.name}:{prefix}.{suffix}",
                    str(local_output_dir / f"{output_stem}.{suffix}"),
                ],
                timeout=60,
            )
        rc = int((local_output_dir / f"{output_stem}.rc").read_text().strip())
        return (
            rc,
            (local_output_dir / f"{output_stem}.out").read_text(errors="replace"),
            (local_output_dir / f"{output_stem}.err").read_text(errors="replace"),
        )


def locate_opencode(explicit: str | Path | None) -> Path:
    candidates = [explicit, os.getenv("OPENCODE_BIN"), shutil.which("opencode")]
    for candidate in candidates:
        if candidate and Path(candidate).is_file():
            return Path(candidate).resolve()
    raise FileNotFoundError(
        "OpenCode binary not found. Pass --opencode-bin, set OPENCODE_BIN, or run scripts/install_opencode.sh"
    )


def load_instances(
    dataset: str,
    split: str,
    instance_ids: set[str] | None = None,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    from datasets import load_dataset, load_from_disk

    path = Path(dataset)
    if path.exists() and ((path / "state.json").exists() or (path / "dataset_dict.json").exists()):
        loaded = load_from_disk(str(path))
    elif path.exists():
        loaded = load_dataset(str(path), split=split)
    else:
        if os.getenv("HF_HUB_OFFLINE") or os.getenv("HF_DATASETS_OFFLINE"):
            raise FileNotFoundError(
                f"dataset path does not exist while HuggingFace offline mode is enabled: {dataset}"
            )
        loaded = load_dataset(dataset, split=split)
    if hasattr(loaded, "keys") and split in loaded:
        loaded = loaded[split]
    result = []
    for row in loaded:
        item = dict(row)
        if instance_ids and item.get("instance_id") not in instance_ids:
            continue
        result.append(item)
        if limit and len(result) >= limit:
            break
    if instance_ids:
        missing = instance_ids - {item["instance_id"] for item in result}
        if missing:
            raise ValueError(f"instances not found in dataset: {sorted(missing)}")
    return result


@dataclass
class RunSettings:
    output_dir: Path
    opencode_bin: Path
    upstream_base_url: str
    api_key: str
    backend_kind: str
    backend_admin_url: str | None
    backend_session_admin_url: str | None
    backend_session_id: str | None
    backend_session_scope: str
    program_id: str | None
    image_dir: Path | None
    image_namespace: str
    timeout: float
    extra_body: dict[str, Any]
    endpoint_routing: EndpointRouting = field(default_factory=EndpointRouting)
    replay_trace: Path | None = None
    replay_wire_backend: str | None = None
    stop_on_mismatch: bool = True
    cancel_event: threading.Event | None = None
    ams_hooks: AMSProgramHooks | None = None


def _task_prompt(instance: dict[str, Any]) -> str:
    return (
        "Resolve this SWE-bench issue in /testbed. Preserve public behavior outside the requested fix, "
        "do not edit tests, and leave the working tree with the implementation applied.\n\n"
        f"Instance: {instance['instance_id']}\n\n"
        f"{instance['problem_statement']}"
    )


def run_instance(instance: dict[str, Any], team: TeamConfig, settings: RunSettings) -> dict[str, Any]:
    instance_id = str(instance["instance_id"])
    result_dir = settings.output_dir / instance_id
    result_dir.mkdir(parents=True, exist_ok=True)
    trace_path = result_dir / "trace.json"
    recorder = TraceRecorder(trace_path, instance_id)
    default_backend = BackendLifecycle(
        kind=settings.backend_kind,
        admin_url=settings.backend_admin_url,
        session_admin_url=settings.backend_session_admin_url,
        session_id=settings.backend_session_id,
        program_id=settings.program_id,
        session_scope=settings.backend_session_scope,
    )
    route_backends = {
        name: endpoint.lifecycle() for name, endpoint in settings.endpoint_routing.endpoints.items()
    }
    routes = {
        name: ProxyRoute(
            name=name,
            upstream_base_url=endpoint.base_url,
            backend=route_backends[name],
            replay_wire_backend=endpoint.wire_backend,
            extra_body=endpoint.extra_body,
            component_id=endpoint.component_id or name,
        )
        for name, endpoint in settings.endpoint_routing.endpoints.items()
    }
    replay_path = settings.replay_trace
    if replay_path and replay_path.is_dir():
        direct = replay_path / f"{instance_id}.json"
        nested = replay_path / instance_id / "trace.json"
        replay_path = direct if direct.is_file() else nested
    replay = ReplayController(replay_path, settings.stop_on_mismatch)
    outcome: dict[str, Any] = {"instance_id": instance_id, "model_patch": "", "model_name_or_path": "opencode-team"}
    uses_default_route = any(
        role.name not in settings.endpoint_routing.roles
        and role.model not in settings.endpoint_routing.models
        for role in team.roles()
    )
    try:
        image = ensure_image(instance_id, settings.image_dir, settings.image_namespace)
        if uses_default_route:
            default_backend.open(instance_id)
        for backend in route_backends.values():
            backend.open(instance_id)
        admission_barrier = FileAdmissionBarrier.from_environment(
            instance_id, settings.cancel_event
        )
        if os.getenv(
            "OPENCODE_AME_G2_STATE_STRATIFIED_CAPTURE_CONFIG", ""
        ).strip():
            from .g2_state_stratified_event_capture import (
                G2StateStratifiedEventCapture,
            )

            event_state_capture = G2StateStratifiedEventCapture.from_environment(
                instance_id, settings.cancel_event
            )
        elif os.getenv("OPENCODE_AME_STATE_STRATIFIED_CAPTURE_CONFIG", "").strip():
            from .state_stratified_event_capture import StateStratifiedEventCapture

            event_state_capture = StateStratifiedEventCapture.from_environment(
                instance_id, settings.cancel_event
            )
        else:
            event_state_capture = FileEventStateCapture.from_environment(
                instance_id, settings.cancel_event
            )
        if admission_barrier is not None and event_state_capture is not None:
            raise RuntimeError(
                "admission barrier and event-state capture cannot be enabled together"
            )
        proxy_settings = ProxySettings(
            settings.upstream_base_url,
            settings.api_key,
            default_backend,
            recorder,
            replay,
            settings.replay_wire_backend,
            settings.extra_body,
            settings.timeout,
            routes_by_role={
                role: routes[endpoint_name]
                for role, endpoint_name in settings.endpoint_routing.roles.items()
            },
            routes_by_model={
                model: routes[endpoint_name]
                for model, endpoint_name in settings.endpoint_routing.models.items()
            },
            semantic_root_id=instance_id,
            ams_hooks=settings.ams_hooks,
            admission_barrier=admission_barrier,
            event_state_capture=event_state_capture,
        )
        with (
            RecordingProxy(proxy_settings) as proxy,
            DockerTask(image, instance_id) as container,
            tempfile.TemporaryDirectory(prefix="opencode-agent-team-") as temporary,
        ):
            temp = Path(temporary)
            config_path = temp / "opencode.json"
            prompt_path = temp / "task.md"
            config_path.write_text(
                json.dumps(
                    build_opencode_config(team, f"http://host.docker.internal:{proxy.port}"),
                    ensure_ascii=False,
                )
            )
            prompt_path.write_text(_task_prompt(instance))
            container.copy_in(settings.opencode_bin, "/opt/opencode")
            ripgrep = shutil.which("rg")
            if ripgrep:
                container.copy_in(ripgrep, "/usr/local/bin/rg")
            container.copy_in(config_path, "/tmp/opencode.json")
            container.copy_in(prompt_path, "/tmp/task.md")
            chmod_targets = ["/opt/opencode", "/usr/local/bin/rg"] if ripgrep else ["/opt/opencode"]
            container.exec(["chmod", "+x", *chmod_targets])
            command = [
                "sh",
                "-lc",
                (
                    f"cd /testbed && /opt/opencode --log-level DEBUG run --title={shlex.quote(instance_id)} "
                    "--format json --agent swe-lead < /tmp/task.md"
                ),
            ]
            container_env = {
                "AGENT_TEAM_API_KEY": "proxy-local-key",
                "OPENCODE_CONFIG": "/tmp/opencode.json",
                "OPENCODE_DISABLE_AUTOUPDATE": "true",
                "OPENCODE_DISABLE_DEFAULT_PLUGINS": "true",
                "OPENCODE_DISABLE_LSP_DOWNLOAD": "true",
                "OPENCODE_DISABLE_MODELS_FETCH": "true",
                "NO_PROXY": "127.0.0.1,localhost,host.docker.internal",
                "no_proxy": "127.0.0.1,localhost,host.docker.internal",
            }
            jsc_max_heap = os.getenv("OPENCODE_JSC_MAX_HEAP_BYTES", "").strip()
            if jsc_max_heap:
                container_env["JSC_gcMaxHeapSize"] = jsc_max_heap
            jsc_large_heap = os.getenv("OPENCODE_JSC_LARGE_HEAP_BYTES", "").strip()
            if jsc_large_heap:
                container_env["JSC_largeHeapSize"] = jsc_large_heap
            rc, stdout, stderr = container.exec_detached_capture(
                command,
                result_dir,
                settings.timeout,
                container_env,
                cancel_event=settings.cancel_event,
                fatal_event=proxy_settings.fatal_replay_event,
                fatal_errors=proxy_settings.fatal_replay_errors,
            )
            (result_dir / "opencode.stdout.jsonl").write_text(stdout)
            (result_dir / "opencode.stderr.log").write_text(stderr)
            patch_rc, patch, patch_error = container.exec_detached_capture(
                ["git", "-C", "/testbed", "diff", "--binary"],
                result_dir,
                120,
                {},
                output_stem="git-diff",
                cancel_event=settings.cancel_event,
            )
            outcome["model_patch"] = patch
            outcome["opencode_exit_code"] = rc
            process_error = None if rc == 0 and patch_rc == 0 else (stderr + patch_error)[-2000:]
            outcome["error"] = process_error or replay.completion_error()
            (result_dir / "model.patch").write_text(patch)
    # Persist a result for every failed benchmark instance, including Docker,
    # backend lifecycle, proxy, and output-capture failures.
    except Exception as exc:  # noqa: BLE001
        outcome["error"] = f"{type(exc).__name__}: {exc}"
        (result_dir / "runner_error.txt").write_text(outcome["error"])
    finally:
        for backend in reversed(list(route_backends.values())):
            backend.close()
        if uses_default_route:
            default_backend.close()
        if settings.ams_hooks is not None:
            settings.ams_hooks.root_closed(instance_id)
        outcome["replay"] = replay.completion_status()
        replay_error = replay.completion_error()
        if replay_error and not outcome.get("error"):
            outcome["error"] = replay_error
        outcome["stats"] = recorder.finish()
        (result_dir / "result.json").write_text(json.dumps(outcome, ensure_ascii=False, indent=2))
    return outcome


def write_predictions(path: Path, results: Iterable[dict[str, Any]]) -> None:
    predictions = {
        item["instance_id"]: {
            "instance_id": item["instance_id"],
            "model_name_or_path": item["model_name_or_path"],
            "model_patch": item["model_patch"],
        }
        for item in results
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(predictions, ensure_ascii=False, indent=2))


def _percentile(values: list[float], percentile: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[max(0, math.ceil(percentile * len(ordered)) - 1)]


def _inflight_profile(requests: list[dict[str, Any]]) -> dict[str, Any]:
    events: list[tuple[float, int]] = []
    for item in requests:
        timing = item.get("timing") or {}
        start = timing.get("started_at_unix_seconds")
        finish = timing.get("finished_at_unix_seconds")
        if start is None or finish is None or float(start) >= float(finish):
            continue
        events.extend(((float(start), 1), (float(finish), -1)))
    if not events:
        return {
            "evidence_status": "NOT_RECORDED",
            "interval_count": 0,
            "peak": None,
            "time_weighted_mean": None,
        }
    events.sort(key=lambda item: (item[0], item[1]))
    origin = events[0][0]
    previous = origin
    current = 0
    peak = 0
    area = 0.0
    seconds_by_concurrency: Counter[int] = Counter()
    for timestamp, delta in events:
        duration = timestamp - previous
        if duration > 0:
            seconds_by_concurrency[current] += duration
            area += current * duration
        current += delta
        peak = max(peak, current)
        previous = timestamp
    span = events[-1][0] - origin
    return {
        "evidence_status": "EXACT_CLIENT_INFLIGHT_INTERVALS",
        "interpretation": (
            "upstream requests admitted by the proxy, including backend queueing; "
            "not identical to GPU-running requests"
        ),
        "interval_count": len(events) // 2,
        "origin_timestamp_s": origin,
        "finish_timestamp_s": events[-1][0],
        "span_seconds": span,
        "peak": peak,
        "time_weighted_mean": area / span if span else 0.0,
        "seconds_by_concurrency": {
            str(key): value
            for key, value in sorted(seconds_by_concurrency.items())
            if value > 0
        },
    }


def aggregate_results(
    path: Path,
    results: list[dict[str, Any]],
    output_dir: Path,
    wall_seconds: float,
    workers: int,
) -> dict[str, Any]:
    requests: list[dict[str, Any]] = []
    task_rows: list[dict[str, Any]] = []
    for result in results:
        instance_id = str(result["instance_id"])
        trace_path = output_dir / instance_id / "trace.json"
        if trace_path.is_file():
            try:
                trace = json.loads(trace_path.read_text())
            except (OSError, ValueError):
                trace = {}
            if isinstance(trace.get("requests"), list):
                requests.extend(item for item in trace["requests"] if isinstance(item, dict))
        task_rows.append(
            {
                "instance_id": instance_id,
                "error": result.get("error"),
                "patch_bytes": len(str(result.get("model_patch") or "").encode()),
                "wall_seconds": (result.get("stats") or {}).get("wall_seconds"),
                "request_count": (result.get("stats") or {}).get("request_count", 0),
            }
        )

    successful = [item for item in requests if not item.get("error")]
    latencies = [
        float((item.get("timing") or {}).get("latency_seconds"))
        for item in successful
        if (item.get("timing") or {}).get("latency_seconds") is not None
    ]
    prompt_tokens = sum(int((item.get("usage") or {}).get("prompt_tokens") or 0) for item in successful)
    completion_tokens = sum(int((item.get("usage") or {}).get("completion_tokens") or 0) for item in successful)
    cached_tokens = sum(
        int(
            ((item.get("usage") or {}).get("prompt_tokens_details") or {}).get("cached_tokens")
            or (item.get("usage") or {}).get("cached_tokens")
            or 0
        )
        for item in successful
    )

    def buckets(key: str) -> dict[str, dict[str, int | float]]:
        grouped: dict[str, dict[str, int | float]] = {}
        for item in successful:
            name = str(item.get(key) or "unknown")
            bucket = grouped.setdefault(
                name,
                {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0},
            )
            usage = item.get("usage") or {}
            bucket["requests"] += 1
            bucket["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            bucket["completion_tokens"] += int(usage.get("completion_tokens") or 0)
            bucket["cached_prompt_tokens"] += int(
                (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
                or usage.get("cached_tokens")
                or 0
            )
        for bucket in grouped.values():
            bucket["cache_hit_rate"] = (
                bucket["cached_prompt_tokens"] / bucket["prompt_tokens"]
                if bucket["prompt_tokens"]
                else 0
            )
        return grouped

    replay_rows = [item["replay"] for item in requests if isinstance(item.get("replay"), dict)]
    replay_matched = sum(bool(item.get("matched")) for item in replay_rows)
    replay_repaired = sum(bool(item.get("repaired")) for item in replay_rows)
    transitions = Counter(
        str((item.get("context") or {}).get("transition") or "unknown") for item in successful
    )
    failed_tasks = sum(bool(item.get("error")) for item in results)
    latency_sum = sum(latencies)
    trajectory_wall_times = [
        float(item["wall_seconds"])
        for item in task_rows
        if item.get("wall_seconds") is not None
    ]
    trajectory_wall_sum = sum(trajectory_wall_times)
    semantic_events = [
        event
        for item in requests
        for event in (item.get("semantic_terminal_events") or [])
        if isinstance(event, dict)
    ]
    cmm_close_seconds = [
        float(item["cmm_close_seconds"])
        for item in semantic_events
        if item.get("cmm_close_seconds") is not None
    ]
    summary: dict[str, Any] = {
        "schema_version": 1,
        "workers": workers,
        "wall_seconds": wall_seconds,
        "task_count": len(results),
        "successful_task_count": len(results) - failed_tasks,
        "failed_task_count": failed_tasks,
        "tasks_with_patch_count": sum(bool(item.get("model_patch")) for item in results),
        "tasks_per_wall_second": len(results) / wall_seconds if wall_seconds else 0,
        "request_count": len(requests),
        "successful_request_count": len(successful),
        "failed_request_count": len(requests) - len(successful),
        "requests_per_wall_second": len(successful) / wall_seconds if wall_seconds else 0,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_prompt_tokens": cached_tokens,
        "cache_hit_rate": cached_tokens / prompt_tokens if prompt_tokens else 0,
        "completion_tokens_per_wall_second": completion_tokens / wall_seconds if wall_seconds else 0,
        "completion_tokens_per_inference_second": completion_tokens / latency_sum if latency_sum else 0,
        "latency_seconds": {
            "mean": latency_sum / len(latencies) if latencies else None,
            "p50": _percentile(latencies, 0.50),
            "p90": _percentile(latencies, 0.90),
            "p95": _percentile(latencies, 0.95),
            "p99": _percentile(latencies, 0.99),
        },
        "trajectory_wall_seconds": {
            "sample_count": len(trajectory_wall_times),
            "mean": trajectory_wall_sum / len(trajectory_wall_times)
            if trajectory_wall_times
            else None,
            "p50": _percentile(trajectory_wall_times, 0.50),
            "p90": _percentile(trajectory_wall_times, 0.90),
            "p95": _percentile(trajectory_wall_times, 0.95),
            "p99": _percentile(trajectory_wall_times, 0.99),
        },
        "replay": {
            "request_count": len(replay_rows),
            "matched_count": replay_matched,
            "mismatched_count": len(replay_rows) - replay_matched,
            "repaired_count": replay_repaired,
            "match_rate": replay_matched / len(replay_rows) if replay_rows else None,
        },
        "context_transitions": dict(sorted(transitions.items())),
        "client_inflight_requests": {
            "all_endpoints": _inflight_profile(requests),
            "per_endpoint": {
                endpoint: _inflight_profile(
                    [item for item in requests if str(item.get("endpoint") or "unknown") == endpoint]
                )
                for endpoint in sorted(
                    {str(item.get("endpoint") or "unknown") for item in requests}
                )
            },
        },
        "semantics": {
            "terminal_event_count": len(semantic_events),
            "cmm_session_close_count": sum(
                item.get("scope_release") == "CMM_SESSION_CLOSED"
                for item in semantic_events
            ),
            "component_retirement_authorized_count": sum(
                bool(item.get("component_retirement_authorized"))
                for item in semantic_events
            ),
            "component_retirement_forbidden_count": sum(
                not bool(item.get("component_retirement_authorized"))
                for item in semantic_events
            ),
            "decisions_with_cross_root_or_continuation_protection": sum(
                bool(item.get("protected_application_ids"))
                for item in semantic_events
            ),
            "decisions_with_cross_root_protection": sum(
                bool(item.get("cross_root_protection"))
                for item in semantic_events
            ),
            "cmm_close_seconds": {
                "mean": (
                    sum(cmm_close_seconds) / len(cmm_close_seconds)
                    if cmm_close_seconds
                    else None
                ),
                "p50": _percentile(cmm_close_seconds, 0.50),
                "p95": _percentile(cmm_close_seconds, 0.95),
                "max": max(cmm_close_seconds) if cmm_close_seconds else None,
            },
        },
        "per_model": buckets("model"),
        "per_agent": buckets("opencode_agent"),
        "per_endpoint": buckets("endpoint"),
        "tasks": task_rows,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    temporary.replace(path)
    return summary
