from __future__ import annotations

import argparse
import concurrent.futures
import json
import math
import os
import signal
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

from dotenv import load_dotenv
from ams import AMSProgramHooks

from .backend import BACKEND_KINDS, SESSION_SCOPES
from .config import (
    DEFAULT_BASE_URL,
    DEFAULT_MAIN_MODEL,
    DEFAULT_SUBAGENT_MODEL,
    TeamConfig,
    load_json_object,
)
from .network import ensure_local_no_proxy
from .routing import EndpointRouting, load_endpoint_routing
from .runner import (
    RunSettings,
    aggregate_results,
    load_instances,
    locate_opencode,
    run_instance,
    write_predictions,
)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run an OpenCode multi-model team on SWE-bench.")
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--split", default="test")
    parser.add_argument("--instance-id", action="append", default=[])
    parser.add_argument(
        "--instance-id-file",
        type=Path,
        action="append",
        default=[],
        help="Text file containing one instance id per line; blank lines and # comments are ignored.",
    )
    parser.add_argument("--limit", type=int)
    parser.add_argument("--workers", type=int, default=1, help="Number of SWE tasks to execute concurrently.")
    parser.add_argument(
        "--task-rps",
        type=float,
        help=(
            "Rate at which SWE tasks are submitted to the worker pool. "
            "By default, all tasks are submitted immediately."
        ),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs/opencode-agent-team"))
    parser.add_argument("--image-dir", type=Path)
    parser.add_argument("--image-namespace", default="swebench")
    parser.add_argument("--opencode-bin")
    parser.add_argument("--env-file", type=Path, default=Path(".env"))
    parser.add_argument("--api-key-env", default="API_KEY")
    parser.add_argument("--base-url", default=DEFAULT_BASE_URL)
    parser.add_argument("--backend", choices=BACKEND_KINDS, default="openai")
    parser.add_argument("--backend-admin-url")
    parser.add_argument(
        "--backend-session-admin-url",
        help="direct SGLang control plane used for open_session/close_session",
    )
    parser.add_argument("--backend-session-id")
    parser.add_argument(
        "--backend-session-scope",
        choices=SESSION_SCOPES,
        default="task",
        help=(
            "Bind ours backend sessions to one whole root task or to each "
            "OpenCode application continuation."
        ),
    )
    parser.add_argument("--program-id")
    parser.add_argument("--request-metadata", type=Path, help="JSON object merged into every inference request.")
    parser.add_argument(
        "--endpoint-config",
        type=Path,
        help="JSON mapping roles/models to one or more inference endpoints; see configs/multi-engine.example.json.",
    )
    parser.add_argument("--replay-trace", type=Path)
    parser.add_argument("--replay-wire-backend", choices=("sglang", "vllm", "continuum"))
    parser.add_argument(
        "--continue-on-replay-mismatch",
        action="store_true",
        help=(
            "record backend mismatches, repair the response from the captured trace, "
            "and continue replay"
        ),
    )
    parser.add_argument("--timeout", type=float, default=3600)
    parser.add_argument("--lead-model", default=DEFAULT_MAIN_MODEL)
    parser.add_argument("--investigator-model", default=DEFAULT_SUBAGENT_MODEL)
    parser.add_argument("--planner-model", default=DEFAULT_SUBAGENT_MODEL)
    parser.add_argument("--reviewer-model", default=DEFAULT_SUBAGENT_MODEL)
    parser.add_argument("--lead-steps", type=int, default=36)
    parser.add_argument("--subagent-steps", type=int, default=12)
    return parser


def _load_instance_ids(explicit_ids: list[str], files: list[Path]) -> set[str]:
    instance_ids = set(explicit_ids)
    for path in files:
        try:
            lines = path.read_text().splitlines()
        except OSError as exc:
            raise SystemExit(f"failed to read --instance-id-file {path}: {exc}") from exc
        file_ids = {
            line
            for raw_line in lines
            if (line := raw_line.strip()) and not line.startswith("#")
        }
        if not file_ids:
            raise SystemExit(f"--instance-id-file contains no instance ids: {path}")
        instance_ids.update(file_ids)
    return instance_ids


def _is_local_url(value: str) -> bool:
    host = urlparse(value).hostname
    return host in {"127.0.0.1", "localhost", "0.0.0.0", "host.docker.internal"}


def _requires_api_key(args: argparse.Namespace, team: TeamConfig, endpoint_routing: EndpointRouting) -> bool:
    used_endpoints = set(endpoint_routing.roles.values()) | set(endpoint_routing.models.values())
    uses_default_route = any(
        role.name not in endpoint_routing.roles
        and role.model not in endpoint_routing.models
        for role in team.roles()
    )
    if uses_default_route and args.backend == "openai" and not _is_local_url(args.base_url):
        return True
    return any(
        endpoint.backend_kind == "openai" and not _is_local_url(endpoint.base_url)
        for name, endpoint in endpoint_routing.endpoints.items()
        if name in used_endpoints
    )


def main(argv: list[str] | None = None) -> int:
    ensure_local_no_proxy()
    args = _parser().parse_args(argv)
    if args.workers < 1:
        raise SystemExit("--workers must be at least 1")
    if args.task_rps is not None and (
        not math.isfinite(args.task_rps) or args.task_rps <= 0
    ):
        raise SystemExit("--task-rps must be a finite number greater than 0")
    if args.workers > 1 and (args.backend_session_id or args.program_id):
        raise SystemExit(
            "--backend-session-id/--program-id cannot be shared by concurrent tasks; "
            "let the runner allocate one lifecycle id per task"
        )
    opencode = locate_opencode(args.opencode_bin)
    team = TeamConfig(
        lead_model=args.lead_model,
        investigator_model=args.investigator_model,
        planner_model=args.planner_model,
        reviewer_model=args.reviewer_model,
        lead_steps=args.lead_steps,
        subagent_steps=args.subagent_steps,
    )
    endpoint_routing = load_endpoint_routing(args.endpoint_config)
    ams_enabled = os.getenv("OPENCODE_AMS_ENABLE", "1").lower() not in {
        "0",
        "false",
        "no",
        "off",
    }
    if not ams_enabled:
        endpoint_routing = endpoint_routing.without_program_semantics()
    endpoint_routing.validate_team(
        {role.name for role in team.roles()},
        set(team.model_ids()),
    )
    load_dotenv(args.env_file, override=False)
    api_key = os.getenv(args.api_key_env)
    if not api_key:
        if _requires_api_key(args, team, endpoint_routing):
            raise SystemExit(f"missing API key: set {args.api_key_env} in {args.env_file} or the environment")
        api_key = "local-dummy-key"
    if args.workers > 1:
        fixed_routes = [
            name
            for name, endpoint in endpoint_routing.endpoints.items()
            if endpoint.session_id or endpoint.program_id
        ]
        if fixed_routes:
            raise SystemExit(
                "concurrent tasks cannot share fixed session_id/program_id values in endpoint config: "
                f"{sorted(fixed_routes)}"
            )
    cancel_event = threading.Event()
    semantic_sessions_enabled = ams_enabled and (
        args.backend_session_scope == "application_continuation"
        or any(
            endpoint.session_scope == "application_continuation"
            for endpoint in endpoint_routing.endpoints.values()
        )
    )
    ams_hooks = AMSProgramHooks.from_config(
        enabled=semantic_sessions_enabled,
        publisher_config_path=os.getenv(
            "OPENCODE_AME_ONLINE_SEMANTIC_PUBLISHER_CONFIG"
        ),
    )
    settings = RunSettings(
        output_dir=args.output_dir,
        opencode_bin=opencode,
        upstream_base_url=args.base_url,
        api_key=api_key,
        backend_kind=args.backend,
        backend_admin_url=args.backend_admin_url,
        backend_session_admin_url=args.backend_session_admin_url,
        backend_session_id=args.backend_session_id,
        backend_session_scope=args.backend_session_scope,
        program_id=args.program_id,
        image_dir=args.image_dir,
        image_namespace=args.image_namespace,
        timeout=args.timeout,
        extra_body=load_json_object(args.request_metadata),
        endpoint_routing=endpoint_routing,
        replay_trace=args.replay_trace,
        replay_wire_backend=args.replay_wire_backend,
        stop_on_mismatch=not args.continue_on_replay_mismatch,
        cancel_event=cancel_event,
        ams_hooks=ams_hooks,
    )
    instance_ids = _load_instance_ids(args.instance_id, args.instance_id_file)
    instances = load_instances(args.dataset, args.split, instance_ids or None, args.limit)
    if len(instances) > 1 and args.replay_trace and args.replay_trace.is_file():
        raise SystemExit("multiple-task replay requires --replay-trace to be a directory containing per-task traces")
    started = time.perf_counter()
    results_by_id: dict[str, dict[str, object]] = {}
    total = len(instances)
    previous_handlers: dict[int, object] = {}

    def request_cancel(signum: int, _frame: object) -> None:
        print(f"received signal {signum}; cancelling active SWE tasks...", flush=True)
        cancel_event.set()

    for signum in (signal.SIGINT, signal.SIGTERM):
        previous_handlers[signum] = signal.getsignal(signum)
        signal.signal(signum, request_cancel)
    try:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {}
            submission_interval = 1.0 / args.task_rps if args.task_rps is not None else None
            next_submission_at = time.perf_counter()
            pacing_cancelled = False
            for index, instance in enumerate(instances, 1):
                if submission_interval is not None and index > 1 and not pacing_cancelled:
                    next_submission_at += submission_interval
                    delay = next_submission_at - time.perf_counter()
                    if delay > 0:
                        pacing_cancelled = cancel_event.wait(delay)
                instance_id = str(instance["instance_id"])
                print(f"[submit {index}/{total}] {instance_id}", flush=True)
                futures[pool.submit(run_instance, instance, team, settings)] = instance_id
            for completed, future in enumerate(concurrent.futures.as_completed(futures), 1):
                instance_id = futures[future]
                try:
                    result = future.result()
                except Exception as exc:  # noqa: BLE001
                    # run_instance normally persists failures; this guards the executor boundary itself.
                    result = {
                        "instance_id": instance_id,
                        "model_name_or_path": "opencode-team",
                        "model_patch": "",
                        "error": f"{type(exc).__name__}: {exc}",
                        "stats": {},
                    }
                results_by_id[instance_id] = result
                print(
                    json.dumps(
                        {
                            "completed": f"{completed}/{total}",
                            "instance_id": instance_id,
                            "error": result.get("error"),
                        },
                        ensure_ascii=False,
                    ),
                    flush=True,
                )
    finally:
        if ams_hooks is not None:
            ams_hooks.close()
        for signum, handler in previous_handlers.items():
            signal.signal(signum, handler)
    results = [results_by_id[str(instance["instance_id"])] for instance in instances]
    wall_seconds = time.perf_counter() - started
    predictions_path = args.output_dir / "preds.json"
    write_predictions(predictions_path, results)
    summary_path = args.output_dir / "summary.json"
    aggregate_results(summary_path, results, args.output_dir, wall_seconds, args.workers)
    failures = sum(bool(result.get("error")) for result in results)
    print(
        f"wrote {len(results)} predictions to {predictions_path} and aggregate metrics to {summary_path}; "
        f"failures={failures}; wall_seconds={wall_seconds:.3f}"
    )
    return 130 if cancel_event.is_set() else (1 if failures else 0)


if __name__ == "__main__":
    sys.exit(main())
