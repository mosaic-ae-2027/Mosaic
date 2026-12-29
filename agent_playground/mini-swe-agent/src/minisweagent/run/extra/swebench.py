#!/usr/bin/env python3

"""Run mini-SWE-agent on SWE-bench instances in batch mode."""
# Read this first: https://mini-swe-agent.com/latest/usage/swebench/  (usage docs)

import concurrent.futures
import json
import os
import random
import re
import subprocess
import threading
import time
import traceback
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import typer
import yaml
from datasets import load_dataset
from jinja2 import StrictUndefined, Template
from rich.live import Live

from minisweagent import Environment
from minisweagent.agents.default import DefaultAgent
from minisweagent.config import builtin_config_dir, get_config_path
from minisweagent.environments import get_environment
from minisweagent.models import get_model
from minisweagent.run.extra.utils.batch_progress import RunBatchProgressManager
from minisweagent.run.utils.save import save_traj
from minisweagent.utils.log import add_file_handler, logger
from minisweagent.utils.sglang_request_curves import (
    build_call_metrics_for_plots,
    get_step_curves,
    plot_prefill_tokens_vs_time,
    plot_step_curves,
)

_HELP_TEXT = """Run mini-SWE-agent on SWEBench instances.

[not dim]
More information about the usage: [bold green]https://mini-swe-agent.com/latest/usage/swebench/[/bold green]
[/not dim]
"""

app = typer.Typer(rich_markup_mode="rich", add_completion=False)

DATASET_MAPPING = {
    "full": "princeton-nlp/SWE-Bench",
    "verified": "princeton-nlp/SWE-Bench_Verified",
    "lite": "princeton-nlp/SWE-Bench_Lite",
    "multimodal": "princeton-nlp/SWE-Bench_Multimodal",
    "multilingual": "swe-bench/SWE-Bench_Multilingual",
    "smith": "SWE-bench/SWE-smith",
    "_test": "klieret/swe-bench-dummy-test-dataset",
}


_OUTPUT_FILE_LOCK = threading.Lock()
_ROLLOUTS_FILE_LOCK = threading.Lock()


class ProgressTrackingAgent(DefaultAgent):
    """Simple wrapper around DefaultAgent that provides progress updates."""

    def __init__(
        self,
        *args,
        progress_manager: RunBatchProgressManager,
        instance_id: str = "",
        checkpoint_path: Path | None = None,
        checkpoint_interval_steps: int = 0,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self.progress_manager: RunBatchProgressManager = progress_manager
        self.instance_id = instance_id
        self._checkpoint_path = checkpoint_path
        self._checkpoint_interval_steps = max(0, int(checkpoint_interval_steps))
        self._last_checkpoint_step = 0

    def step(self) -> dict:
        """Override step to provide progress updates."""
        self.progress_manager.update_instance_status(
            self.instance_id, f"Step {self.model.n_calls + 1:3d} (${self.model.cost:.2f})"
        )
        response = super().step()

        if self._checkpoint_path is not None and self._checkpoint_interval_steps > 0:
            step_idx = int(self.model.n_calls)
            if step_idx - self._last_checkpoint_step >= self._checkpoint_interval_steps:
                save_traj(
                    self,
                    self._checkpoint_path,
                    print_path=False,
                    exit_status="running",
                    result=None,
                    instance_id=self.instance_id,
                )
                self._last_checkpoint_step = step_idx

        return response


def get_swebench_docker_image_name(instance: dict) -> str:
    """Get the image name for a SWEBench instance."""
    image_name = instance.get("image_name", None)
    if image_name is None:
        # Docker doesn't allow double underscore, so we replace them with a magic token
        iid = instance["instance_id"]
        id_docker_compatible = iid.replace("__", "_1776_")
        image_name = f"docker.io/swebench/sweb.eval.x86_64.{id_docker_compatible}:latest".lower()
    return image_name


def get_sb_environment(config: dict, instance: dict, traj_replay_path: str = "") -> Environment:
    env_config = dict(config.get("environment") or {})
    env_config["environment_class"] = env_config.get("environment_class", "docker")
    image_name = get_swebench_docker_image_name(instance)
    if env_config["environment_class"] == "docker":
        env_config["image"] = image_name
    elif env_config["environment_class"] == "singularity":
        env_config["image"] = "docker://" + image_name
    elif env_config["environment_class"] == "replay_mock":
        resolved_traj_path = traj_replay_path or config.get("model", {}).get("model_kwargs", {}).get("traj_replay_path", "")
        if not resolved_traj_path:
            mkw = config.get("model", {}).get("model_kwargs", {}) or {}
            if mkw.get("traj_replay_enable"):
                root = str(mkw.get("traj_replay_root") or ".")
                tmpl = mkw.get(
                    "traj_replay_template",
                    "{root}/swebench_output_kimi/{instance_id}/{instance_id}.traj.json",
                )
                resolved_traj_path = str(tmpl.format(root=root, instance_id=instance["instance_id"]))
        if resolved_traj_path:
            env_config["traj_replay_path"] = resolved_traj_path
    env = get_environment(env_config)
    if startup_command := config.get("run", {}).get("env_startup_command"):
        startup_command = Template(startup_command, undefined=StrictUndefined).render(**instance)
        out = env.execute(startup_command)
        if out["returncode"] != 0:
            raise RuntimeError(f"Error executing startup command: {out}")
    return env


def update_preds_file(output_path: Path, instance_id: str, model_name: str, result: str):
    """Update the output JSON file with results from a single instance."""
    with _OUTPUT_FILE_LOCK:
        output_data = {}
        if output_path.exists():
            output_data = json.loads(output_path.read_text())
        output_data[instance_id] = {
            "model_name_or_path": model_name,
            "instance_id": instance_id,
            "model_patch": result,
        }
        output_path.write_text(json.dumps(output_data, indent=2))


def remove_from_preds_file(output_path: Path, instance_id: str):
    """Remove an instance from the predictions file."""
    if not output_path.exists():
        return
    with _OUTPUT_FILE_LOCK:
        output_data = json.loads(output_path.read_text())
        if instance_id in output_data:
            del output_data[instance_id]
            output_path.write_text(json.dumps(output_data, indent=2))


def _load_rollouts_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except Exception:
        return {}


def update_rollouts_file(
    output_path: Path,
    instance_id: str,
    rollout_idx: int,
    model_name: str,
    result: str,
    *,
    task_id: str,
    exit_status: str,
) -> None:
    """Append/overwrite a rollout result for an instance."""
    with _ROLLOUTS_FILE_LOCK:
        output_data: dict = _load_rollouts_file(output_path)
        entries = output_data.get(instance_id, [])
        if not isinstance(entries, list):
            entries = []

        new_entry = {
            "rollout_idx": int(rollout_idx),
            "task_id": task_id,
            "model_name_or_path": model_name,
            "model_patch": result,
            "exit_status": exit_status,
        }

        replaced = False
        for i, entry in enumerate(entries):
            if isinstance(entry, dict) and entry.get("rollout_idx") == rollout_idx:
                entries[i] = new_entry
                replaced = True
                break
        if not replaced:
            entries.append(new_entry)

        entries.sort(key=lambda e: int(e.get("rollout_idx", 0)) if isinstance(e, dict) else 0)
        output_data[instance_id] = entries
        output_path.write_text(json.dumps(output_data, indent=2))


def get_completed_rollouts(output_path: Path, instance_id: str) -> set[int]:
    output_data = _load_rollouts_file(output_path)
    entries = output_data.get(instance_id, [])
    completed: set[int] = set()
    if isinstance(entries, list):
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            try:
                completed.add(int(entry.get("rollout_idx")))
            except Exception:
                continue
    return completed


def _infer_router_admin_url(model) -> str:
    """Infer router admin URL from the model's actual query base URL."""
    candidates = []
    config_base_url = getattr(getattr(model, "config", None), "base_url", "")
    if isinstance(config_base_url, str) and config_base_url.strip():
        candidates.append(config_base_url.strip())
    client_base_url = getattr(getattr(model, "client", None), "base_url", "")
    if client_base_url:
        candidates.append(str(client_base_url).strip())

    for base_url in candidates:
        parts = urlsplit(base_url)
        if parts.scheme and parts.netloc:
            return urlunsplit((parts.scheme, parts.netloc, "", "", ""))
    return ""


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _round_or_none(value: float | None, ndigits: int = 6) -> float | None:
    return round(value, ndigits) if value is not None else None


def _percentile(values: list[float], percentile: float) -> float | None:
    """Linear-interpolated percentile without pulling in numpy."""
    if not values:
        return None
    xs = sorted(values)
    if len(xs) == 1:
        return xs[0]
    rank = (len(xs) - 1) * (percentile / 100.0)
    lo = int(rank)
    hi = min(lo + 1, len(xs) - 1)
    weight = rank - lo
    return xs[lo] * (1.0 - weight) + xs[hi] * weight


def build_instance_request_metrics(agent: DefaultAgent | None, model: Any) -> list[dict[str, Any]]:
    """Build one row per LLM request for timings JSON and run-level aggregation."""
    if agent is None:
        return []

    merged = build_call_metrics_for_plots(model, agent)
    request_metrics: list[dict[str, Any]] = []
    for i, row in enumerate(merged, start=1):
        prefill_tokens = _safe_int(row.get("prefill_tokens"))
        cached_tokens = _safe_int(row.get("cached_tokens"))
        completion_tokens = _safe_int(row.get("completion_tokens"))
        prefill_s = _safe_float(row.get("prefill_time_sec"))
        decode_s = _safe_float(row.get("decode_s"))
        wait_s = _safe_float(row.get("wait_s"))
        latency_s = _safe_float(row.get("total_s"))
        if latency_s is None:
            parts = [v for v in (wait_s, prefill_s, decode_s) if v is not None]
            latency_s = sum(parts) if parts else None

        cache_hit_rate = None
        if prefill_tokens is not None and prefill_tokens > 0 and cached_tokens is not None:
            cache_hit_rate = cached_tokens / prefill_tokens

        request_metrics.append(
            {
                "request_index": i,
                "latency_s": _round_or_none(latency_s),
                "wait_s": _round_or_none(wait_s),
                "prefill_s": _round_or_none(prefill_s),
                "decode_s": _round_or_none(decode_s),
                "prefill_tokens": prefill_tokens,
                "cached_tokens": cached_tokens,
                "completion_tokens": completion_tokens,
                "cache_hit_rate": _round_or_none(cache_hit_rate),
            }
        )
    return request_metrics


def summarize_request_metrics(request_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize per-request latency and cache metrics."""
    latencies = [v for r in request_metrics if (v := _safe_float(r.get("latency_s"))) is not None]
    waits = [v for r in request_metrics if (v := _safe_float(r.get("wait_s"))) is not None]
    prefills = [v for r in request_metrics if (v := _safe_float(r.get("prefill_s"))) is not None]
    decodes = [v for r in request_metrics if (v := _safe_float(r.get("decode_s"))) is not None]
    cache_rates = [v for r in request_metrics if (v := _safe_float(r.get("cache_hit_rate"))) is not None]
    cached_sum = 0
    prefill_sum = 0
    for r in request_metrics:
        cached = _safe_int(r.get("cached_tokens"))
        prefill = _safe_int(r.get("prefill_tokens"))
        if cached is not None and prefill is not None and prefill > 0:
            cached_sum += cached
            prefill_sum += prefill

    return {
        "request_count": len(request_metrics),
        "latency_count": len(latencies),
        "avg_latency_s": _round_or_none(sum(latencies) / len(latencies) if latencies else None),
        "p90_latency_s": _round_or_none(_percentile(latencies, 90)),
        "p95_latency_s": _round_or_none(_percentile(latencies, 95)),
        "p99_latency_s": _round_or_none(_percentile(latencies, 99)),
        "avg_wait_s": _round_or_none(sum(waits) / len(waits) if waits else None),
        "p90_wait_s": _round_or_none(_percentile(waits, 90)),
        "p95_wait_s": _round_or_none(_percentile(waits, 95)),
        "p99_wait_s": _round_or_none(_percentile(waits, 99)),
        "wait_count": len(waits),
        "total_wait_s": _round_or_none(sum(waits) if waits else None),
        "total_prefill_s": _round_or_none(sum(prefills) if prefills else None),
        "total_decode_s": _round_or_none(sum(decodes) if decodes else None),
        "avg_cache_hit_rate": _round_or_none(sum(cache_rates) / len(cache_rates) if cache_rates else None),
        "weighted_cache_hit_rate": _round_or_none(cached_sum / prefill_sum if prefill_sum > 0 else None),
        "cache_hit_rate_count": len(cache_rates),
        "cached_tokens": cached_sum if prefill_sum > 0 else None,
        "prefill_tokens_with_cache": prefill_sum if prefill_sum > 0 else None,
    }


def _derive_instance_latency_from_steps(payload: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    """Fallback for older timing files that do not have an explicit instance block."""
    starts: list[float] = []
    ends: list[float] = []

    env_prepare = payload.get("env_prepare")
    if isinstance(env_prepare, dict):
        if (v := _safe_float(env_prepare.get("start_ts"))) is not None:
            starts.append(v)
        if (v := _safe_float(env_prepare.get("end_ts"))) is not None:
            ends.append(v)

    for step in payload.get("steps") or []:
        if not isinstance(step, dict):
            continue
        for key in ("query", "tool"):
            block = step.get(key)
            if not isinstance(block, dict):
                continue
            if (v := _safe_float(block.get("start_ts"))) is not None:
                starts.append(v)
            for end_key in ("end_ts", "last_token_ts"):
                if (v := _safe_float(block.get(end_key))) is not None:
                    ends.append(v)

    if not starts or not ends:
        return None, None, None
    start_ts = min(starts)
    end_ts = max(ends)
    return start_ts, end_ts, max(0.0, end_ts - start_ts)


def build_instance_time_breakdown(payload: dict[str, Any], latency_s: float | None) -> dict[str, Any]:
    """Build an additive instance-level time breakdown from step timings."""
    wait_s = 0.0
    wait_count = 0
    prefill_s = 0.0
    decode_s = 0.0
    query_s = 0.0
    tool_s = 0.0
    query_count = 0
    tool_count = 0

    for step in payload.get("steps") or []:
        if not isinstance(step, dict):
            continue

        query = step.get("query") or {}
        if isinstance(query, dict):
            query_total = _safe_float(query.get("total_s"))
            query_wait = _safe_float(query.get("server_wait_s"))
            if query_wait is None:
                query_wait = _safe_float(query.get("wait_s"))
            query_prefill = _safe_float(query.get("prefill_s"))
            query_decode = _safe_float(query.get("decode_s"))
            if query_total is not None:
                query_s += query_total
                query_count += 1
            else:
                parts = [v for v in (query_prefill, query_decode) if v is not None]
                if parts:
                    query_s += sum(parts)
                    query_count += 1
            if query_wait is not None:
                wait_s += query_wait
                wait_count += 1
            if query_prefill is not None:
                prefill_s += query_prefill
            if query_decode is not None:
                decode_s += query_decode

        tool = step.get("tool") or {}
        if isinstance(tool, dict):
            tool_total = _safe_float(tool.get("total_s"))
            if tool_total is not None:
                tool_s += tool_total
                tool_count += 1

    # Prefer prefill+decode for additive accounting, but fall back to query total
    # for older timing files that only have query.total_s.
    query_accounted_s = prefill_s + decode_s
    if query_accounted_s <= 0 and query_s > 0:
        query_accounted_s = query_s
        prefill_s = query_s

    accounted_s = wait_s + query_accounted_s + tool_s
    residual_s = None
    if latency_s is not None:
        residual_s = max(0.0, latency_s - accounted_s)

    return {
        "wait_s": _round_or_none(wait_s if wait_count > 0 else None),
        "prefill_s": _round_or_none(prefill_s),
        "decode_s": _round_or_none(decode_s),
        "query_s": _round_or_none(query_s),
        "tool_s": _round_or_none(tool_s),
        "residual_s": _round_or_none(residual_s),
        "accounted_s": _round_or_none(accounted_s),
        "wait_count": wait_count,
        "query_count": query_count,
        "tool_count": tool_count,
    }


def instance_metric_from_timing_payload(payload: dict[str, Any], *, timing_file: str) -> dict[str, Any]:
    instance = payload.get("instance")
    if isinstance(instance, dict):
        start_ts = _safe_float(instance.get("start_ts"))
        end_ts = _safe_float(instance.get("end_ts"))
        latency_s = _safe_float(instance.get("latency_s"))
        if latency_s is None:
            latency_s = _safe_float(instance.get("total_s"))
        if latency_s is None and start_ts is not None and end_ts is not None:
            latency_s = max(0.0, end_ts - start_ts)
    else:
        start_ts, end_ts, latency_s = _derive_instance_latency_from_steps(payload)

    requests = _request_metrics_from_timing_payload(payload)
    breakdown = build_instance_time_breakdown(payload, latency_s)
    return {
        "instance_id": str(payload.get("instance_id") or ""),
        "task_id": str(payload.get("task_id") or payload.get("instance_id") or ""),
        "rollout_idx": _safe_int(payload.get("rollout_idx")),
        "latency_s": _round_or_none(latency_s),
        "prefill_s": breakdown.get("prefill_s"),
        "decode_s": breakdown.get("decode_s"),
        "tool_s": breakdown.get("tool_s"),
        "wait_s": breakdown.get("wait_s"),
        "residual_s": breakdown.get("residual_s"),
        "start_ts": start_ts,
        "end_ts": end_ts,
        "exit_status": instance.get("exit_status") if isinstance(instance, dict) else payload.get("exit_status"),
        "request_count": len(requests),
        "time_breakdown": breakdown,
        "timing_file": timing_file,
    }


def summarize_instance_time_breakdown(instance_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize additive time breakdown across instances."""
    totals = {
        "prefill_s": 0.0,
        "decode_s": 0.0,
        "query_s": 0.0,
        "tool_s": 0.0,
        "wait_s": 0.0,
        "residual_s": 0.0,
        "accounted_s": 0.0,
    }
    count = 0
    wait_instance_count = 0
    for row in instance_metrics:
        breakdown = row.get("time_breakdown")
        if not isinstance(breakdown, dict):
            continue
        count += 1
        if _safe_float(breakdown.get("wait_s")) is not None:
            wait_instance_count += 1
        for key in totals:
            if (v := _safe_float(breakdown.get(key))) is not None:
                totals[key] += v

    total_latency = sum(
        v for row in instance_metrics if (v := _safe_float(row.get("latency_s"))) is not None
    )
    out = {
        "instance_count": count,
        "total_latency_s": _round_or_none(total_latency),
        "total_prefill_s": _round_or_none(totals["prefill_s"]),
        "total_decode_s": _round_or_none(totals["decode_s"]),
        "total_query_s": _round_or_none(totals["query_s"]),
        "total_tool_s": _round_or_none(totals["tool_s"]),
        "total_wait_s": _round_or_none(totals["wait_s"] if wait_instance_count else None),
        "total_residual_s": _round_or_none(totals["residual_s"]),
        "total_accounted_s": _round_or_none(totals["accounted_s"]),
        "wait_instance_count": wait_instance_count,
        "avg_prefill_s": _round_or_none(totals["prefill_s"] / count if count else None),
        "avg_decode_s": _round_or_none(totals["decode_s"] / count if count else None),
        "avg_query_s": _round_or_none(totals["query_s"] / count if count else None),
        "avg_tool_s": _round_or_none(totals["tool_s"] / count if count else None),
        "avg_wait_s": _round_or_none(totals["wait_s"] / wait_instance_count if wait_instance_count else None),
        "avg_residual_s": _round_or_none(totals["residual_s"] / count if count else None),
        "timing_note": (
            "wait_s is BFCL/kvcached-style backend waiting_time when response.sglext.timing is present: "
            "request arrival/submission until prefill starts. prefill_s/decode_s use backend timing when present, "
            "otherwise client-side streaming TTFT and first-token-to-end timestamps. residual_s is leftover "
            "instance wall time not covered by wait/prefill/decode/tool."
        ),
    }
    if total_latency > 0:
        out |= {
            "prefill_fraction": _round_or_none(totals["prefill_s"] / total_latency),
            "decode_fraction": _round_or_none(totals["decode_s"] / total_latency),
            "tool_fraction": _round_or_none(totals["tool_s"] / total_latency),
            "wait_fraction": _round_or_none(totals["wait_s"] / total_latency if wait_instance_count else None),
            "residual_fraction": _round_or_none(totals["residual_s"] / total_latency),
        }
    return out


def summarize_instance_metrics(instance_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """Summarize end-to-end instance latency metrics."""
    latencies = [v for r in instance_metrics if (v := _safe_float(r.get("latency_s"))) is not None]
    return {
        "instance_count": len(instance_metrics),
        "latency_count": len(latencies),
        "avg_latency_s": _round_or_none(sum(latencies) / len(latencies) if latencies else None),
        "p90_latency_s": _round_or_none(_percentile(latencies, 90)),
        "p95_latency_s": _round_or_none(_percentile(latencies, 95)),
        "p99_latency_s": _round_or_none(_percentile(latencies, 99)),
        "time_breakdown": summarize_instance_time_breakdown(instance_metrics),
    }


def _request_metrics_from_timing_payload(payload: dict[str, Any]) -> list[dict[str, Any]]:
    requests = payload.get("requests")
    if isinstance(requests, list):
        return [r for r in requests if isinstance(r, dict)]

    # Backward-compatible fallback for older timing files.
    out: list[dict[str, Any]] = []
    for i, step in enumerate(payload.get("steps") or [], start=1):
        if not isinstance(step, dict):
            continue
        query = step.get("query") or {}
        if not isinstance(query, dict):
            continue
        out.append(
            {
                "request_index": i,
                "latency_s": _round_or_none(_safe_float(query.get("total_s"))),
                "wait_s": _round_or_none(
                    _safe_float(query.get("server_wait_s"))
                    if _safe_float(query.get("server_wait_s")) is not None
                    else _safe_float(query.get("wait_s"))
                ),
                "prefill_s": _round_or_none(_safe_float(query.get("prefill_s"))),
                "decode_s": _round_or_none(_safe_float(query.get("decode_s"))),
                "prefill_tokens": None,
                "cached_tokens": None,
                "completion_tokens": None,
                "cache_hit_rate": None,
            }
        )
    return out


def write_run_request_metrics(
    *,
    output_path: Path,
    task_ids: set[str],
    run_start_ts: float,
    run_end_ts: float,
    workers: int,
    rps: float,
) -> None:
    """Aggregate instance-level latency and request/cache metrics across the current run."""
    request_rows: list[dict[str, Any]] = []
    instance_rows: list[dict[str, Any]] = []
    timing_files = sorted(output_path.glob("**/*.timings.json"))
    matched_timing_file_count = 0
    for timing_path in timing_files:
        try:
            payload = json.loads(timing_path.read_text())
        except Exception:
            continue
        if not isinstance(payload, dict):
            continue
        task_id = str(payload.get("task_id") or payload.get("instance_id") or "")
        if task_id not in task_ids:
            continue
        matched_timing_file_count += 1
        instance_id = str(payload.get("instance_id") or "")
        rollout_idx = _safe_int(payload.get("rollout_idx"))
        rel_timing_file = str(timing_path.relative_to(output_path))
        instance_rows.append(instance_metric_from_timing_payload(payload, timing_file=rel_timing_file))
        for request in _request_metrics_from_timing_payload(payload):
            row = dict(request)
            row["instance_id"] = instance_id
            row["task_id"] = task_id
            row["rollout_idx"] = rollout_idx
            row["timing_file"] = rel_timing_file
            request_rows.append(row)

    wall_time_s = max(0.0, run_end_ts - run_start_ts)
    summary = summarize_instance_metrics(instance_rows)
    summary |= {
        "throughput_instances_per_s": _round_or_none((len(instance_rows) / wall_time_s) if wall_time_s > 0 else None),
        # Backward-compatible alias; this is instance throughput, not per-request throughput.
        "throughput_rps": _round_or_none((len(instance_rows) / wall_time_s) if wall_time_s > 0 else None),
        "request_throughput_rps": _round_or_none((len(request_rows) / wall_time_s) if wall_time_s > 0 else None),
    }
    request_summary = summarize_request_metrics(request_rows)

    time_breakdown = summary.get("time_breakdown", {})
    output = {
        "run": {
            "start_ts": run_start_ts,
            "end_ts": run_end_ts,
            "wall_time_s": _round_or_none(wall_time_s),
            "workers": int(workers),
            "rps_start_rate": float(rps),
            "task_count": len(task_ids),
            "timing_file_count": matched_timing_file_count,
            "timing_file_scanned_count": len(timing_files),
        },
        "summary": summary,
        "time_breakdown": time_breakdown,
        "request_summary": request_summary,
        "instances": instance_rows,
        "requests": request_rows,
    }
    metrics_path = output_path / "run_request_metrics.json"
    metrics_path.write_text(json.dumps(output, indent=2))
    logger.info(
        "Wrote run metrics to %s: instances=%s throughput_instances_per_s=%s avg_latency_s=%s p95_latency_s=%s request_avg_cache_hit_rate=%s",
        metrics_path,
        summary.get("instance_count"),
        summary.get("throughput_instances_per_s"),
        summary.get("avg_latency_s"),
        summary.get("p95_latency_s"),
        request_summary.get("avg_cache_hit_rate"),
    )


def save_instance_request_curve_plots(
    *,
    rollout_dir: Path,
    instance_id: str,
    task_id: str,
    agent: DefaultAgent | None,
    model: Any,
    config: dict,
) -> None:
    """Write SGLang/step timing curve PNGs into the instance rollout directory (best-effort)."""
    if agent is None:
        return
    try:
        merged = build_call_metrics_for_plots(model, agent)
        if not merged:
            return
        curves = get_step_curves(merged)
        plot_step_curves(
            curves,
            instance_id=task_id,
            save_path=rollout_dir / f"{instance_id}.sglang_step_curves.png",
        )
        history_keep = int(config.get("agent", {}).get("history_keep", 0))
        plot_prefill_tokens_vs_time(
            merged,
            history_keep,
            instance_id=task_id,
            save_path=rollout_dir / f"{instance_id}.prefill_time_curves.png",
        )
    except Exception as exc:  # pragma: no cover - best-effort
        logger.warning("Request curve plots failed for %s: %s", instance_id, exc)


def release_router_program(program_id: str, model) -> None:
    """Best-effort: ask router to drop any per-program state for this program_id."""
    router_admin_url = _infer_router_admin_url(model)
    if not router_admin_url:
        return

    try:
        import requests  # type: ignore
    except Exception as exc:  # pragma: no cover - best-effort dependency
        logger.warning(f"Could not import 'requests'; skipping release for program_id={program_id}: {exc}")
        return

    url = f"{router_admin_url.rstrip('/')}/programs/release"
    try:
        resp = requests.post(url, json={"program_id": str(program_id)}, timeout=2.0)
        if resp.status_code in (404, 405):
            return
        if resp.status_code >= 400:  # pragma: no cover - best-effort
            body = (resp.text or "").strip().replace("\n", " ")
            logger.warning(f"Router release failed for program_id={program_id}: HTTP {resp.status_code} {body[:200]}")
    except Exception as exc:  # pragma: no cover - best-effort
        logger.warning(f"Router release request failed for program_id={program_id}: {exc}")


def _env_enabled(name: str, default: bool = False) -> bool:
    raw = os.getenv(name, "")
    if not raw:
        return default
    return raw.lower() in {"1", "true", "yes", "on"}


def _model_class_matches(model_config: dict, name: str) -> bool:
    model_class = str(model_config.get("model_class") or "").lower()
    return model_class == name or name in model_class


def _kvcached_session_id(task_id: str) -> str:
    prefix = (
        os.getenv("MSWEA_KVCACHED_SESSION_PREFIX", "").strip()
        or os.getenv("MSWEA_CONTAINER_RUN_LABEL", "").strip()
        or "minisweagent"
    )
    return f"{prefix}:{task_id}"


def open_sglang_session(session_id: str, model) -> None:
    """Open an SGLang session so kvcached can use it as a KV ownership scope."""
    admin_url = _infer_router_admin_url(model)
    if not admin_url:
        raise RuntimeError(f"Could not infer SGLang admin URL for session_id={session_id}")

    try:
        import requests  # type: ignore
    except Exception as exc:  # pragma: no cover - dependency should exist in benchmark envs
        raise RuntimeError(f"Could not import 'requests' to open SGLang session {session_id}: {exc}") from exc

    capacity = int(os.getenv("MSWEA_KVCACHED_SESSION_CAPACITY_OF_STR_LEN", "4000000"))
    url = f"{admin_url.rstrip('/')}/open_session"
    resp = requests.post(url, json={"session_id": session_id, "capacity_of_str_len": capacity}, timeout=10.0)
    if resp.status_code >= 400:
        body = (resp.text or "").strip().replace("\n", " ")
        raise RuntimeError(f"Failed to open SGLang session {session_id}: HTTP {resp.status_code} {body[:300]}")
    logger.info(f"Opened SGLang session for kvcached: {session_id}")


def close_sglang_session(session_id: str, model) -> None:
    """Best-effort close for the per-instance SGLang session."""
    admin_url = _infer_router_admin_url(model)
    if not admin_url:
        return

    try:
        import requests  # type: ignore
    except Exception as exc:  # pragma: no cover - best-effort dependency
        logger.warning(f"Could not import 'requests'; skipping SGLang session close for {session_id}: {exc}")
        return

    url = f"{admin_url.rstrip('/')}/close_session"
    try:
        resp = requests.post(url, json={"session_id": session_id}, timeout=5.0)
        if resp.status_code >= 400:  # pragma: no cover - best-effort
            body = (resp.text or "").strip().replace("\n", " ")
            logger.warning(f"Failed to close SGLang session {session_id}: HTTP {resp.status_code} {body[:200]}")
        else:
            logger.info(f"Closed SGLang session for kvcached: {session_id}")
    except Exception as exc:  # pragma: no cover - best-effort
        logger.warning(f"SGLang session close request failed for {session_id}: {exc}")


def process_instance(
    instance: dict,
    output_dir: Path,
    config: dict,
    progress_manager: RunBatchProgressManager,
    instance_number: int = 0,
    rollout_idx: int = 1,
    rollouts_per_instance: int = 1,
    checkpoint_interval_steps: int = 0,
    cleanup_images: bool = False,
    plot_request_curves: bool = True,
) -> None:
    """Process a single SWEBench instance."""
    instance_start_ts = time.time()
    instance_id = instance["instance_id"]
    task_id = instance_id if rollouts_per_instance <= 1 else f"{instance_id}#r{rollout_idx:02d}"
    instance_dir = output_dir / instance_id
    rollout_dir = (
        instance_dir
        if rollouts_per_instance <= 1
        else (instance_dir / "rollouts" / f"r{rollout_idx:02d}")
    )
    # avoid inconsistent state if something here fails and there's leftover previous files
    if rollouts_per_instance <= 1:
        remove_from_preds_file(output_dir / "preds.json", instance_id)
        (instance_dir / f"{instance_id}.traj.json").unlink(missing_ok=True)
    else:
        (rollout_dir / f"{instance_id}.traj.json").unlink(missing_ok=True)

    model_config = config.get("model", {}).copy()
    # Ensure per-instance model_kwargs is not shared across worker threads.
    model_config["model_kwargs"] = dict(model_config.get("model_kwargs", {}) or {})
    thunderagent_enabled = os.getenv("MSWEA_THUNDERAGENT_PROGRAM_ID", "").lower() in {"1", "true", "yes", "on"}
    thunderagent_program_id = str(instance_number)
    if thunderagent_enabled:
        extra_body = dict(model_config["model_kwargs"].get("extra_body") or {})
        extra_body["program_id"] = thunderagent_program_id
        model_config["model_kwargs"]["extra_body"] = extra_body
    is_vllm_model = model_config.get("model_class") == "vllm" or "vllm" in model_config.get("model_class", "").lower()
    kvcached_session_enabled = (
        _model_class_matches(model_config, "sglang")
        and not thunderagent_enabled
        and _env_enabled("MSWEA_KVCACHED_SESSION_PARAMS", default=True)
    )
    sglang_session_id = _kvcached_session_id(task_id) if kvcached_session_enabled else ""
    if kvcached_session_enabled:
        extra_body = dict(model_config["model_kwargs"].get("extra_body") or {})
        session_params = dict(extra_body.get("session_params") or {})
        # Use SGLang sessions only as per-instance ownership scopes for kvcached.
        # Do not set `rid` or `replace`: mini-swe-agent already sends the full
        # conversation on every request, and SGLang's replace-without-rid path
        # mutates req_nodes while iterating in current builds.
        session_params.update({"id": sglang_session_id})
        session_params.pop("replace", None)
        session_params.pop("rid", None)
        extra_body["session_params"] = session_params
        model_config["model_kwargs"]["extra_body"] = extra_body

    # Skill-style constrained replay: bind the correct traj file per instance_id.
    instance_traj_replay_path = ""
    if model_config["model_kwargs"].get("traj_replay_enable"):
        root = str(model_config["model_kwargs"].get("traj_replay_root") or ".")
        tmpl = model_config["model_kwargs"].get(
            "traj_replay_template",
            "{root}/swebench_output_kimi/{instance_id}/{instance_id}.traj.json",
        )
        traj_path = str(tmpl.format(root=root, instance_id=instance_id))
        if not Path(traj_path).exists():
            raise FileNotFoundError(f"Traj replay file missing for instance_id={instance_id}: {traj_path}")
        model_config["model_kwargs"]["traj_replay_path"] = traj_path
        instance_traj_replay_path = traj_path

    model = get_model(config=model_config)
    task = instance["problem_statement"]

    progress_manager.on_instance_start(task_id)
    progress_manager.update_instance_status(task_id, "Pulling/starting docker")

    agent = None
    extra_info = None
    env = None
    env_prepare_timing: dict | None = None
    sglang_session_opened = False

    try:
        if kvcached_session_enabled:
            open_sglang_session(sglang_session_id, model)
            sglang_session_opened = True
        env_prepare_start_ts = time.time()
        try:
            env = get_sb_environment(config, instance, traj_replay_path=instance_traj_replay_path)
        finally:
            env_prepare_end_ts = time.time()
            env_prepare_timing = {
                "start_ts": env_prepare_start_ts,
                "end_ts": env_prepare_end_ts,
                "total_s": max(0.0, env_prepare_end_ts - env_prepare_start_ts),
                "environment_class": config.get("environment", {}).get("environment_class", "docker"),
                "image": get_swebench_docker_image_name(instance),
            }
        agent = ProgressTrackingAgent(
            model,
            env,
            progress_manager=progress_manager,
            instance_id=task_id,
            checkpoint_path=rollout_dir / f"{instance_id}.traj.json",
            checkpoint_interval_steps=checkpoint_interval_steps,
            **config.get("agent", {}),
        )
        exit_status, result = agent.run(task)
    except Exception as e:
        logger.error(f"Error processing instance {instance_id}: {e}", exc_info=True)
        exit_status, result = type(e).__name__, str(e)
        extra_info = {"traceback": traceback.format_exc()}
    finally:
        def write_timing_snapshot() -> None:
            rollout_dir.mkdir(parents=True, exist_ok=True)
            timing_path = rollout_dir / f"{instance_id}.timings.json"
            instance_end_ts = time.time()
            request_metrics = build_instance_request_metrics(agent, model)
            timing_payload = {
                "instance_id": instance_id,
                "task_id": task_id,
                "rollout_idx": rollout_idx,
                "rollouts_per_instance": rollouts_per_instance,
                "instance": {
                    "start_ts": instance_start_ts,
                    "end_ts": instance_end_ts,
                    "total_s": max(0.0, instance_end_ts - instance_start_ts),
                    "latency_s": max(0.0, instance_end_ts - instance_start_ts),
                    "exit_status": exit_status,
                },
                "env_prepare": env_prepare_timing,
                "sglang_session": {
                    "enabled": bool(kvcached_session_enabled),
                    "opened": bool(sglang_session_opened),
                    "session_id": sglang_session_id or None,
                    "replace": None,
                },
                "steps": getattr(agent, "step_timings", []) if agent is not None else [],
                "requests": request_metrics,
                "request_summary": summarize_request_metrics(request_metrics),
            }
            timing_path.write_text(json.dumps(timing_payload, indent=2))

        # Persist an early snapshot before save/cleanup, then overwrite it at the end
        # so successful runs capture the full per-instance processing latency.
        try:
            write_timing_snapshot()
        except Exception as timing_error:  # pragma: no cover - best-effort
            logger.warning(f"Failed to write timings for {instance_id}: {timing_error}")

        save_traj(
            agent,
            rollout_dir / f"{instance_id}.traj.json",
            exit_status=exit_status,
            result=result,
            extra_info=extra_info,
            instance_id=instance_id,
            print_fct=logger.info,
        )
        # Temporarily disabled: we only persist JSON request metrics for now to keep
        # high-concurrency runs lightweight.
        # if plot_request_curves:
        #     save_instance_request_curve_plots(
        #         rollout_dir=rollout_dir,
        #         instance_id=instance_id,
        #         task_id=task_id,
        #         agent=agent,
        #         model=model,
        #         config=config,
        #     )
        if rollouts_per_instance <= 1:
            update_preds_file(output_dir / "preds.json", instance_id, model.config.model_name, result)
        else:
            update_rollouts_file(
                output_dir / "preds_rollouts.json",
                instance_id,
                rollout_idx,
                model.config.model_name,
                result,
                task_id=task_id,
                exit_status=exit_status,
            )
        if thunderagent_enabled:
            release_router_program(thunderagent_program_id, model)
        if sglang_session_opened and sglang_session_id:
            close_sglang_session(sglang_session_id, model)
        if env and hasattr(env, "cleanup"):
            try:
                env.cleanup()
            except Exception as cleanup_error:  # pragma: no cover - best-effort cleanup
                logger.warning(f"Error during environment cleanup for {instance_id}: {cleanup_error}")
        if cleanup_images:
            image_name = get_swebench_docker_image_name(instance)
            docker_executable = getattr(getattr(env, "config", None), "executable", "docker")
            try:
                cleanup_cmds = [
                    [docker_executable, "image", "rm", "-f", image_name],
                ]
                for cmd in cleanup_cmds:
                    result = subprocess.run(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                    if result.returncode != 0:  # pragma: no cover - best-effort cleanup
                        logger.warning(f"Cleanup command failed (code {result.returncode}): {' '.join(cmd)}")
                # Explicitly delete dangling (<none>) layers.
                dangling = subprocess.run(
                    [docker_executable, "images", "-q", "--filter", "dangling=true"],
                    text=True,
                    capture_output=True,
                )
                dangling_ids = [line.strip() for line in dangling.stdout.splitlines() if line.strip()]
                for image_id in dangling_ids:
                    try:
                        containers = subprocess.run(
                            [docker_executable, "ps", "-a", "-q", "--filter", f"ancestor={image_id}"],
                            text=True,
                            capture_output=True,
                        )
                        container_ids = [line.strip() for line in containers.stdout.splitlines() if line.strip()]
                        if container_ids:
                            subprocess.run(
                                [docker_executable, "rm", "-f", *container_ids],
                                stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL,
                            )
                    except Exception:  # pragma: no cover - best-effort cleanup
                        pass
                    result = subprocess.run(
                        [docker_executable, "image", "rm", "-f", image_id],
                        stdout=subprocess.DEVNULL,
                        stderr=subprocess.DEVNULL,
                    )
                    if result.returncode != 0:  # pragma: no cover - best-effort cleanup
                        logger.warning(f"Failed to remove dangling image {image_id} (code {result.returncode})")
            except Exception as cleanup_error:  # pragma: no cover - best-effort cleanup
                logger.warning(f"Error removing image {image_name}: {cleanup_error}")
        try:
            write_timing_snapshot()
        except Exception as timing_error:  # pragma: no cover - best-effort
            logger.warning(f"Failed to write final timings for {instance_id}: {timing_error}")
        progress_manager.on_instance_end(task_id, exit_status)


def filter_instances(
    instances: list[dict], *, filter_spec: str, slice_spec: str = "", shuffle: bool = False
) -> list[dict]:
    """Filter and slice a list of SWEBench instances."""
    if shuffle:
        instances = sorted(instances.copy(), key=lambda x: x["instance_id"])
        # Allow callers (e.g. reproduce scripts) to control shuffle determinism.
        # Default remains stable for reproducibility.
        seed_str = os.getenv("MSWEA_SHUFFLE_SEED", "").strip()
        seed = 42
        if seed_str:
            try:
                seed = int(seed_str)
            except Exception:
                seed = 42
        random.seed(seed)
        random.shuffle(instances)
    before_filter = len(instances)
    instances = [instance for instance in instances if re.match(filter_spec, instance["instance_id"])]
    if (after_filter := len(instances)) != before_filter:
        logger.info(f"Instance filter: {before_filter} -> {after_filter} instances")
    if slice_spec:
        values = [int(x) if x else None for x in slice_spec.split(":")]
        instances = instances[slice(*values)]
        if (after_slice := len(instances)) != before_filter:
            logger.info(f"Instance slice: {before_filter} -> {after_slice} instances")
    return instances


def load_instance_id_list(path: Path) -> list[str]:
    """Load one instance_id per line, preserving order and removing duplicates."""
    ids: list[str] = []
    seen: set[str] = set()
    for line in path.read_text().splitlines():
        iid = line.strip()
        if not iid or iid.startswith("#") or iid in seen:
            continue
        seen.add(iid)
        ids.append(iid)
    if not ids:
        raise ValueError(f"No instance IDs found in {path}")
    return ids


def select_instances_by_id_list(instances: list[dict], instance_ids: list[str]) -> list[dict]:
    """Select instances by ID and reorder them to match instance_ids exactly."""
    instances_by_id = {str(instance["instance_id"]): instance for instance in instances}
    selected: list[dict] = []
    missing: list[str] = []
    for iid in instance_ids:
        instance = instances_by_id.get(iid)
        if instance is None:
            missing.append(iid)
            continue
        selected.append(instance)

    if missing:
        preview = ", ".join(missing[:20])
        suffix = "" if len(missing) <= 20 else f", ... ({len(missing)} total)"
        logger.warning(f"Instance list contains IDs not present in loaded dataset: {preview}{suffix}")
    if not selected:
        raise ValueError("Instance list did not match any loaded dataset instances")
    logger.info(f"Instance list selection: {len(instances)} -> {len(selected)} instances")
    return selected


# fmt: off
@app.command(help=_HELP_TEXT)
def main(
    subset: str = typer.Option("lite", "--subset", help="SWEBench subset to use or path to a dataset", rich_help_panel="Data selection"),
    split: str = typer.Option("dev", "--split", help="Dataset split", rich_help_panel="Data selection"),
    slice_spec: str = typer.Option("", "--slice", help="Slice specification (e.g., '0:5' for first 5 instances)", rich_help_panel="Data selection"),
    filter_spec: str = typer.Option("", "--filter", help="Filter instance IDs by regex", rich_help_panel="Data selection"),
    shuffle: bool = typer.Option(False, "--shuffle", help="Shuffle instances", rich_help_panel="Data selection"),
    instance_list_file: Path | None = typer.Option(None, "--instance-list-file", help="Run instance IDs from this file, preserving file order; one ID per line", rich_help_panel="Data selection"),
    output: str = typer.Option("", "-o", "--output", help="Output directory", rich_help_panel="Basic"),
    workers: int = typer.Option(1, "-w", "--workers", help="Number of worker threads for parallel processing", rich_help_panel="Basic"),
    rps: float = typer.Option(0.0,"--rps",help="Rate (requests per second) to start tasks. 0 means start all immediately.",rich_help_panel="Basic"),
    model: str | None = typer.Option(None, "-m", "--model", help="Model to use", rich_help_panel="Basic"),
    model_class: str | None = typer.Option(None, "-c", "--model-class", help="Model class to use (e.g., 'anthropic' or 'minisweagent.models.anthropic.AnthropicModel')", rich_help_panel="Advanced"),
    redo_existing: bool = typer.Option(False, "--redo-existing", help="Redo existing instances", rich_help_panel="Data selection"),
    config_spec: Path = typer.Option( builtin_config_dir / "extra" / "swebench.yaml", "-c", "--config", help="Path to a config file", rich_help_panel="Basic"),
    environment_class: str | None = typer.Option( None, "--environment-class", help="Environment type to use. Recommended are docker or singularity", rich_help_panel="Advanced"),
    cleanup_images: bool = typer.Option( False, "--cleanup-images", help="Remove SWEBench docker image after each instance", rich_help_panel="Advanced"),
    rollouts_per_instance: int = typer.Option(1, "--rollouts-per-instance", help="Repeat each instance up to N times (rollouts)", rich_help_panel="Data selection"),
    checkpoint_interval_steps: int = typer.Option(0, "--checkpoint-interval-steps", help="Save trajectory every N steps (0 disables)", rich_help_panel="Advanced"),
    plot_request_curves: bool = typer.Option(False, "--plot-request-curves/--no-plot-request-curves", help="Save per-instance prefill/cache timing PNGs (currently disabled in code)", rich_help_panel="Advanced"),
    traj_replay_enable: bool = typer.Option(False, "--traj-replay-enable/--no-traj-replay-enable", rich_help_panel="Advanced"),
    traj_replay_root: Path = typer.Option(Path("."), "--traj-replay-root", help="Root dir for traj replay files (default: current dir)", rich_help_panel="Advanced"),
    traj_replay_template: str = typer.Option(
        "{root}/swebench_output_kimi/{instance_id}/{instance_id}.traj.json",
        "--traj-replay-template",
        help="Template to locate the traj replay file. Supports {root} and {instance_id}.",
        rich_help_panel="Advanced",
    ),
    traj_replay_stop_on_mismatch: bool = typer.Option(
        True,
        "--traj-replay-stop-on-mismatch/--no-traj-replay-stop-on-mismatch",
        rich_help_panel="Advanced",
    ),
    traj_replay_max_tokens_margin: int = typer.Option(64, "--traj-replay-max-tokens-margin", help="Add this many tokens to traj completion_tokens", rich_help_panel="Advanced"),
) -> None:
    # fmt: on
    output_path = Path(output)
    output_path.mkdir(parents=True, exist_ok=True)
    logger.info(f"Results will be saved to {output_path}")
    add_file_handler(output_path / "minisweagent.log")

    dataset_path = DATASET_MAPPING.get(subset, subset)
    logger.info(f"Loading dataset {dataset_path}, split {split}...")
    instances = list(load_dataset(dataset_path, split=split))

    if instance_list_file is not None:
        if filter_spec or slice_spec or shuffle:
            logger.warning("--instance-list-file is set; ignoring --filter/--slice/--shuffle to preserve file order")
        instance_ids = load_instance_id_list(instance_list_file)
        instances = select_instances_by_id_list(instances, instance_ids)
    else:
        instances = filter_instances(instances, filter_spec=filter_spec, slice_spec=slice_spec, shuffle=shuffle)
    rollouts_path = output_path / "preds_rollouts.json"
    single_preds_path = output_path / "preds.json"
    if not redo_existing and rollouts_per_instance <= 1 and single_preds_path.exists():
        existing_instances = list(json.loads(single_preds_path.read_text()).keys())
        logger.info(f"Skipping {len(existing_instances)} existing instances")
        instances = [instance for instance in instances if instance["instance_id"] not in existing_instances]

    tasks: list[tuple[dict, int]] = []
    tasks_by_round: list[list[tuple[dict, int]]] = []
    if rollouts_per_instance <= 1:
        tasks = [(instance, 1) for instance in instances]
    else:
        max_rollouts = max(1, rollouts_per_instance)
        remaining_by_instance: dict[str, set[int]] = {}
        for instance in instances:
            instance_id = instance["instance_id"]
            completed = set() if redo_existing else get_completed_rollouts(rollouts_path, instance_id)
            remaining = {r for r in range(1, max_rollouts + 1) if redo_existing or r not in completed}
            if remaining:
                remaining_by_instance[instance_id] = remaining

        # Ordered pool scheduling: enqueue rollout 1 for all instances first, then
        # rollout 2, etc. (no barrier between rounds).
        for rollout_idx in range(1, max_rollouts + 1):
            round_tasks: list[tuple[dict, int]] = []
            for instance in instances:
                instance_id = instance["instance_id"]
                if rollout_idx in remaining_by_instance.get(instance_id, set()):
                    round_tasks.append((instance, rollout_idx))
            if round_tasks:
                tasks_by_round.append(round_tasks)

        tasks = [t for round_tasks in tasks_by_round for t in round_tasks]

    logger.info(
        f"Running {len(tasks)} tasks ({len(instances)} instances, up to {rollouts_per_instance} rollouts/instance)..."
    )
    task_ids = {
        instance["instance_id"] if rollouts_per_instance <= 1 else f"{instance['instance_id']}#r{rollout_idx:02d}"
        for instance, rollout_idx in tasks
    }

    config_path = get_config_path(config_spec)
    logger.info(f"Loading agent config from '{config_path}'")
    config = yaml.safe_load(config_path.read_text())
    if environment_class is not None:
        config.setdefault("environment", {})["environment_class"] = environment_class
    if model is not None:
        config.setdefault("model", {})["model_name"] = model
    if model_class is not None:
        config.setdefault("model", {})["model_class"] = model_class

    if traj_replay_enable:
        model_kwargs = config.setdefault("model", {}).setdefault("model_kwargs", {})
        model_kwargs["traj_replay_enable"] = True
        model_kwargs["traj_replay_root"] = str(traj_replay_root)
        model_kwargs["traj_replay_template"] = traj_replay_template
        model_kwargs["traj_replay_stop_on_mismatch"] = traj_replay_stop_on_mismatch
        model_kwargs["traj_replay_max_tokens_margin"] = int(traj_replay_max_tokens_margin)

    progress_manager = RunBatchProgressManager(len(tasks), output_path / f"exit_statuses_{time.time()}.yaml")

    def process_futures(futures: dict[concurrent.futures.Future, str]):
        for future in concurrent.futures.as_completed(futures):
            try:
                future.result()
            except concurrent.futures.CancelledError:
                pass
            except Exception as e:
                instance_id = futures[future]
                logger.error(f"Error in future for instance {instance_id}: {e}", exc_info=True)
                progress_manager.on_uncaught_exception(instance_id, e)

    run_start_ts = time.time()
    try:
        with Live(progress_manager.render_group, refresh_per_second=4):
            with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as executor:
                task_counter = 0

                def submit_task(instance: dict, rollout_idx: int) -> tuple[concurrent.futures.Future, str]:
                    nonlocal task_counter
                    task_counter += 1
                    instance_id = instance["instance_id"]
                    task_id = instance_id if rollouts_per_instance <= 1 else f"{instance_id}#r{rollout_idx:02d}"
                    future = executor.submit(
                        process_instance,
                        instance,
                        output_path,
                        config,
                        progress_manager,
                        task_counter,
                        rollout_idx,
                        rollouts_per_instance,
                        checkpoint_interval_steps,
                        cleanup_images,
                        plot_request_curves,
                    )
                    return future, task_id

                if rollouts_per_instance <= 1:
                    if rps > 0:
                        futures: dict[concurrent.futures.Future, str] = {}
                        interval = 1.0 / rps if rps > 0 else 0.0
                        for instance, rollout_idx in tasks:
                            future, task_id = submit_task(instance, rollout_idx)
                            futures[future] = task_id
                            if interval > 0:
                                time.sleep(interval)
                    else:
                        futures = dict(submit_task(instance, rollout_idx) for instance, rollout_idx in tasks)
                    try:
                        process_futures(futures)
                    except KeyboardInterrupt:
                        logger.info("Cancelling all pending jobs. Press ^C again to exit immediately.")
                        for future in futures:
                            if not future.running() and not future.done():
                                future.cancel()
                        process_futures(futures)
                else:
                    if rps > 0:
                        futures = {}
                        interval = 1.0 / rps if rps > 0 else 0.0
                        for instance, rollout_idx in tasks:
                            future, task_id = submit_task(instance, rollout_idx)
                            futures[future] = task_id
                            if interval > 0:
                                time.sleep(interval)
                    else:
                        futures = dict(submit_task(instance, rollout_idx) for instance, rollout_idx in tasks)
                    try:
                        process_futures(futures)
                    except KeyboardInterrupt:
                        logger.info("Cancelling all pending jobs. Press ^C again to exit immediately.")
                        for future in futures:
                            if not future.running() and not future.done():
                                future.cancel()
                        process_futures(futures)
    finally:
        run_end_ts = time.time()
        try:
            write_run_request_metrics(
                output_path=output_path,
                task_ids=task_ids,
                run_start_ts=run_start_ts,
                run_end_ts=run_end_ts,
                workers=workers,
                rps=rps,
            )
        except Exception as exc:  # pragma: no cover - best-effort reporting
            logger.warning("Failed to write run request metrics: %s", exc)


if __name__ == "__main__":
    app()
