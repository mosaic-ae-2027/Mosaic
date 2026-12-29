#!/usr/bin/env python3
"""Collect component-opaque serving, budget, and GPU telemetry.

The collector deliberately consumes only public AMS/CMM state and the
inference engine's Prometheus endpoint.  It does not issue a budget command or
inspect model-specific KV structures.  Each sample is one JSON object in a
JSONL file so a partially completed long run remains analyzable.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping


REPO = Path(__file__).resolve().parents[1]
for path in (REPO, REPO / "kvcached"):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from kvcached.cli.utils import RwLockedShm, ServingInfoStruct

try:
    import pynvml
except ImportError:  # pragma: no cover - deployment fallback
    pynvml = None


_NVML_READY: bool | None = None


def _utc() -> str:
    return datetime.now(timezone.utc).isoformat()


def _serving(ipc_name: str) -> Mapping[str, Any] | None:
    try:
        with RwLockedShm(
            f"kvcached_serving_info_{ipc_name}",
            ServingInfoStruct.SHM_SIZE,
            RwLockedShm.RLOCK,
        ) as mm:
            value = ServingInfoStruct.from_buffer(mm)
    except (FileNotFoundError, OSError, ValueError):
        return None
    return {
        "arrival_count": value.arrival_count,
        "completion_count": value.completion_count,
        "pending_count": value.pending_count,
        "batch_count": value.batch_count,
        "last_batch_latency_us": value.last_batch_latency_us,
        "last_update_ts_us": value.last_update_ts_us,
        "serving_enabled": value.serving_enabled,
        "sample_interval_ms": value.sample_interval_ms,
    }


def _latest_state(ipc_name: str) -> Mapping[str, Any] | None:
    directory = Path("/dev/shm") / f"kvcached_ame_state_stamp_{ipc_name}"
    try:
        # Current journals keep completed stamps out of the pending directory;
        # retain the old flat-layout fallback for existing artifacts.
        paths = list((directory / "terminals").glob("*.terminal.json"))
        if not paths:
            paths = list(directory.glob("*.terminal.json"))
        if not paths:
            return None
        path = max(paths, key=lambda item: item.stat().st_mtime_ns)
        payload = json.loads(path.read_text(encoding="utf-8"))
        stamp = payload.get("state_stamp") or {}
        physical = stamp.get("physical_state") or {}
        memory = physical.get("memory") or {}
        queue = physical.get("queue") or {}
        budget = physical.get("budget") or {}
        return {
            "capture_id": stamp.get("capture_id"),
            "state_sequence": stamp.get("state_sequence"),
            "memory_epoch": stamp.get("memory_epoch"),
            "budget_generation": stamp.get("budget_generation"),
            "budget": budget,
            "memory": {
                key: memory.get(key)
                for key in (
                    "mapped_resident_bytes",
                    "used_bytes",
                    "prealloc_bytes",
                    "allocated_token_blocks",
                    "available_token_blocks",
                    "evictable_token_blocks",
                    "locked_token_blocks",
                    "mandatory_service_locked_token_blocks",
                    "semantic_only_locked_token_blocks",
                    "session_attributed_unique_resident_tokens",
                    "unattributed_allocated_token_blocks",
                )
            },
            "queue": {
                key: queue.get(key)
                for key in ("running_count", "pending_count", "running_batch_is_full")
            },
            # Diagnostic-only evidence for whether PL retention is physically
            # materialized and how much control work is paid.  Neither field
            # is consumed by the online allocation policy.
            "service_progress": physical.get("service_progress"),
            "control_plane_observability": physical.get(
                "control_plane_observability"
            ),
        }
    except (FileNotFoundError, OSError, json.JSONDecodeError, TypeError):
        return None


_METRIC_RE = re.compile(
    r"^(?P<name>[a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{(?P<labels>[^}]*)\})?\s+(?P<value>[-+0-9.eE]+)\s*$"
)

# SGLang emits the scheduler state on every prefill/decode batch.  Prometheus
# names are version/configuration dependent, so keep this small parser as a
# stable fallback for the quantities the experiment needs to explain a GMM
# decision.  The startup script writes one log per engine while retaining the
# combined console log.
_BATCH_LINE_RE = re.compile(
    r"(?P<phase>Prefill|Decode) batch"
    r"(?=.*?token usage: (?P<token_usage>[-+0-9.eE]+))"
    r"(?=.*?#running-req: (?P<running>\d+))"
    r"(?=.*?#queue-req: (?P<queue>\d+))"
)


def _latest_batch(log_path: Path | None) -> Mapping[str, Any] | None:
    if log_path is None:
        return None
    try:
        # Only inspect a short tail: logs can be several GB for a long
        # workload, and this collector is diagnostic rather than a log
        # follower.
        with log_path.open("rb") as stream:
            stream.seek(0, 2)
            stream.seek(max(0, stream.tell() - 64 * 1024))
            text = stream.read().decode("utf-8", errors="replace")
    except (FileNotFoundError, OSError):
        return None
    latest: Mapping[str, Any] | None = None
    for line in text.splitlines():
        match = _BATCH_LINE_RE.search(line)
        if match is None:
            continue
        try:
            latest = {
                "phase": match.group("phase"),
                "token_usage": float(match.group("token_usage")),
                "running_count": int(match.group("running")),
                "pending_count": int(match.group("queue")),
                "source": str(log_path),
            }
        except ValueError:
            continue
    return latest


def _metrics(port: int, *, timeout_s: float) -> Mapping[str, Any]:
    url = f"http://127.0.0.1:{int(port)}/metrics"
    try:
        with urllib.request.urlopen(url, timeout=timeout_s) as response:
            text = response.read().decode("utf-8", errors="replace")
    except (OSError, urllib.error.URLError):
        return {"endpoint_available": False}
    selected: dict[str, Any] = {}
    for line in text.splitlines():
        if not line or line.startswith("#"):
            continue
        match = _METRIC_RE.match(line.strip())
        if not match:
            continue
        name = match.group("name")
        lowered = name.lower()
        # Histogram buckets account for most of /metrics but add no signal to
        # the online allocator.  Keep scalar counters/gauges only; the
        # serving-info SHM remains the authoritative low-cost queue channel.
        if "_bucket" in lowered:
            continue
        if not any(
            key in lowered
            for key in ("token", "running", "queue", "request", "batch", "cache")
        ):
            continue
        labels = match.group("labels")
        key = name if not labels else f"{name}{{{labels}}}"
        try:
            selected[key] = float(match.group("value"))
        except ValueError:
            continue
    return {"endpoint_available": True, "selected": selected}


def _gpu() -> list[Mapping[str, Any]]:
    global _NVML_READY
    if pynvml is not None and _NVML_READY is not False:
        try:
            if _NVML_READY is None:
                pynvml.nvmlInit()
                _NVML_READY = True
            count = pynvml.nvmlDeviceGetCount()
            rows = []
            for index in range(count):
                handle = pynvml.nvmlDeviceGetHandleByIndex(index)
                util = pynvml.nvmlDeviceGetUtilizationRates(handle)
                memory = pynvml.nvmlDeviceGetMemoryInfo(handle)
                rows.append(
                    {
                        "index": index,
                        "utilization_gpu_percent": int(util.gpu),
                        "memory_used_mib": int(memory.used // (1024 * 1024)),
                        "memory_free_mib": int(memory.free // (1024 * 1024)),
                    }
                )
            return rows
        except Exception:
            # Do not retry a broken NVML binding every sample.  Older test
            # environments can still use the command-line compatibility path.
            _NVML_READY = False
    command = [
        "nvidia-smi",
        "--query-gpu=index,utilization.gpu,memory.used,memory.free",
        "--format=csv,noheader,nounits",
    ]
    try:
        output = subprocess.check_output(command, text=True, timeout=2.0)
    except (OSError, subprocess.SubprocessError):
        return []
    rows = []
    for line in output.splitlines():
        fields = [item.strip() for item in line.split(",")]
        if len(fields) != 4:
            continue
        try:
            rows.append(
                {
                    "index": int(fields[0]),
                    "utilization_gpu_percent": int(fields[1]),
                    "memory_used_mib": int(fields[2]),
                    "memory_free_mib": int(fields[3]),
                }
            )
        except ValueError:
            continue
    return rows


def _pool(path: Path) -> Mapping[str, Any] | None:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (FileNotFoundError, OSError, json.JSONDecodeError):
        return None
    return {
        key: value.get(key)
        for key in (
            "component_budgets",
            "pool_budget_bytes",
            "pool_generation",
            "reserve_bytes",
            "status",
            "pending_decision_id",
            "pending_transaction_digest",
        )
    }


def collect(
    *,
    output: Path,
    pool_journal: Path,
    parent_ipc: str,
    child_ipc: str,
    parent_port: int,
    child_port: int,
    parent_log: Path | None,
    child_log: Path | None,
    interval_s: float,
    metrics_interval_s: float,
    metrics_timeout_s: float,
    duration_s: float | None,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    sequence = 0
    next_metrics_at = 0.0
    metrics: dict[str, Mapping[str, Any]] = {
        # A performance run must not synchronously enter the engine's
        # Prometheus handler.  Keep the distinction between an unavailable
        # endpoint and an intentionally disabled diagnostic channel explicit.
        "parent": {
            "endpoint_available": False,
            "stale": True,
            "disabled": metrics_interval_s <= 0,
        },
        "child": {
            "endpoint_available": False,
            "stale": True,
            "disabled": metrics_interval_s <= 0,
        },
    }
    with output.open("a", encoding="utf-8", buffering=1) as stream:
        while duration_s is None or time.monotonic() - started < duration_s:
            sample_started = time.monotonic_ns()
            now = time.monotonic()
            metrics_refreshed = False
            if metrics_interval_s > 0 and now >= next_metrics_at:
                # Prometheus is diagnostic metadata, not the control-plane
                # clock.  Never let a slow /metrics endpoint stretch the GPU
                # sampling period; retain the last result between refreshes.
                metrics = {
                    "parent": dict(_metrics(parent_port, timeout_s=metrics_timeout_s)),
                    "child": dict(_metrics(child_port, timeout_s=metrics_timeout_s)),
                }
                metrics["parent"]["stale"] = False
                metrics["child"]["stale"] = False
                next_metrics_at = now + metrics_interval_s
                metrics_refreshed = True
            # Prometheus is refreshed infrequently.  Re-emitting the same
            # 100+ scalar map at every 1-second sample was pure output and
            # serialization overhead (hundreds of MB per long run).
            parent_metrics = (
                metrics["parent"]
                if metrics_refreshed
                else {
                    "endpoint_available": metrics["parent"].get(
                        "endpoint_available", False
                    ),
                    "stale": True,
                    "disabled": metrics["parent"].get("disabled", False),
                }
            )
            child_metrics = (
                metrics["child"]
                if metrics_refreshed
                else {
                    "endpoint_available": metrics["child"].get(
                        "endpoint_available", False
                    ),
                    "stale": True,
                    "disabled": metrics["child"].get("disabled", False),
                }
            )
            row = {
                "schema_version": "ame.multi-engine-telemetry.v1",
                "sample_index": sequence,
                "timestamp_utc": _utc(),
                "monotonic_ns": sample_started,
                "components": {
                    "parent": {
                        "ipc_name": parent_ipc,
                        "port": parent_port,
                        "serving": _serving(parent_ipc),
                        "state": _latest_state(parent_ipc),
                        "metrics": parent_metrics,
                        "latest_batch": _latest_batch(parent_log),
                    },
                    "child": {
                        "ipc_name": child_ipc,
                        "port": child_port,
                        "serving": _serving(child_ipc),
                        "state": _latest_state(child_ipc),
                        "metrics": child_metrics,
                        "latest_batch": _latest_batch(child_log),
                    },
                },
                "pool": _pool(pool_journal),
                "gpu": _gpu(),
            }
            stream.write(json.dumps(row, sort_keys=True) + "\n")
            sequence += 1
            remaining = interval_s - (time.monotonic_ns() - sample_started) / 1e9
            if remaining > 0:
                time.sleep(remaining)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--pool-journal", type=Path, required=True)
    parser.add_argument("--parent-ipc", required=True)
    parser.add_argument("--child-ipc", required=True)
    parser.add_argument("--parent-port", type=int, default=8000)
    parser.add_argument("--child-port", type=int, default=8001)
    parser.add_argument("--parent-log", type=Path)
    parser.add_argument("--child-log", type=Path)
    parser.add_argument("--interval-s", type=float, default=2.0)
    parser.add_argument(
        "--metrics-interval-s",
        type=float,
        default=60.0,
        help=(
            "Refresh Prometheus /metrics at this period; serving/GPU state is "
            "sampled every --interval-s. Set to 0 to disable the HTTP scrape "
            "during performance runs."
        ),
    )
    parser.add_argument(
        "--metrics-timeout-s",
        type=float,
        default=0.5,
        help="Timeout for each diagnostic /metrics request",
    )
    parser.add_argument("--duration-s", type=float)
    args = parser.parse_args()
    if args.interval_s <= 0:
        parser.error("--interval-s must be positive")
    if args.metrics_interval_s < 0:
        parser.error("--metrics-interval-s must be non-negative (0 disables /metrics)")
    if args.metrics_timeout_s <= 0:
        parser.error("--metrics-timeout-s must be positive")
    collect(
        output=args.output.resolve(),
        pool_journal=args.pool_journal.resolve(),
        parent_ipc=args.parent_ipc,
        child_ipc=args.child_ipc,
        parent_port=args.parent_port,
        child_port=args.child_port,
        parent_log=args.parent_log.resolve() if args.parent_log else None,
        child_log=args.child_log.resolve() if args.child_log else None,
        interval_s=args.interval_s,
        metrics_interval_s=args.metrics_interval_s,
        metrics_timeout_s=args.metrics_timeout_s,
        duration_s=args.duration_s,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
