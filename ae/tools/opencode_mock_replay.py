#!/usr/bin/env python3
"""Docker-free causal sleep-replay client for OpenCode multi-agent AE (`--mock-tools`).

Replays the exact recorded multi-agent request stream from OpenCode's `trace.json`
files (preserving `opencode_session_id`, `parent_session_id`, main-8B vs subagent-4B
routing, exact prompt payloads, and exact completion token counts), replacing Docker
bash execution with a configurable inter-turn sleep delay (`--tool-delay-s`).

Outputs the same `summary.json` schema consumed by `ae/collect_and_plot.py`.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import aiohttp

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def _quantile(xs: list[float], q: float) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    idx = min(len(s) - 1, max(0, int(round(q * (len(s) - 1)))))
    return float(s[idx])


async def _open_sglang_session(http: aiohttp.ClientSession, base_url: str, timeout_s: float) -> str | None:
    url = base_url.rstrip("/") + "/open_session"
    try:
        async with http.post(url, json={"capacity_of_str_len": 1048576, "session_id": None}, timeout=aiohttp.ClientTimeout(total=min(timeout_s, 60.0))) as r:
            body = await r.text()
            if r.status != 200:
                return None
            data = json.loads(body)
            return str(data.get("session_id") or data.get("id")) if isinstance(data, dict) else body.strip('"')
    except Exception:
        return None


async def _close_sglang_session(http: aiohttp.ClientSession, base_url: str, sid: str, timeout_s: float) -> None:
    url = base_url.rstrip("/") + "/close_session"
    try:
        async with http.post(url, json={"session_id": sid}, timeout=aiohttp.ClientTimeout(total=min(timeout_s, 30.0))) as r:
            await r.read()
    except Exception:
        pass


async def _release_ta_program(http: aiohttp.ClientSession, base_url: str, program_id: str) -> None:
    url = base_url.rstrip("/") + "/programs/release"
    try:
        async with http.post(url, json={"program_id": program_id}, timeout=aiohttp.ClientTimeout(total=15.0)) as r:
            await r.read()
    except Exception:
        pass


async def _replay_one_task(
    http: aiohttp.ClientSession,
    instance_id: str,
    trace_path: Path,
    args: argparse.Namespace,
    ams_hooks: Any = None,
    recorded_sleeps: list[float] | None = None,
) -> dict[str, Any]:
    data = json.loads(trace_path.read_text(encoding="utf-8"))
    requests = data.get("requests") or []
    t0 = time.monotonic()

    def _ep_key_for(rec: dict[str, Any]) -> str:
        ep = str(rec.get("endpoint") or "main")
        return "main-8b" if ep in ("main", "main-8b", "parent") else "subagent-4b"

    last_idx_for_sk: dict[tuple[str, str], int] = {}
    first_ams_cid_for_sess: dict[str, str] = {}
    first_ep_for_sess: dict[str, str] = {}
    for i, rec in enumerate(requests):
        s_key = str(rec.get("opencode_session_id") or f"{instance_id}:root")
        ek = _ep_key_for(rec)
        last_idx_for_sk[(ek, s_key)] = i
        if s_key not in first_ams_cid_for_sess:
            first_ams_cid_for_sess[s_key] = f"{s_key}:{ek}"
            first_ep_for_sess[s_key] = ek

    session_sids: dict[tuple[str, str], str] = {}
    ams_meta: dict[str, tuple[Any, Any]] = {}
    closed_ams_cids: set[str] = set()
    per_endpoint: dict[str, dict[str, Any]] = {}
    req_latencies: list[float] = []
    req_ok = 0
    req_fail = 0
    prompt_tokens = 0
    completion_tokens = 0
    cached_tokens = 0
    err_msg: str | None = None

    try:
        prev_sess: str | None = None
        for idx, rec in enumerate(requests):
            ep_key = _ep_key_for(rec)
            sess_id = str(rec.get("opencode_session_id") or f"{instance_id}:root")
            parent_sess_id = rec.get("parent_session_id")
            role = rec.get("opencode_agent")
            is_main = ep_key == "main-8b"
            base_url = args.main_url if is_main else args.subagent_url
            model_name = args.main_model if is_main else args.subagent_model
            comp_id = args.main_component_id if is_main else args.subagent_component_id
            sk = (ep_key, sess_id)
            ams_cid = f"{sess_id}:{ep_key}"
            if ams_cid not in ams_meta:
                ps_key = str(parent_sess_id) if parent_sess_id else None
                # Only emit cross-component parent edges to AMS; same-component
                # edges (source == target) are rejected by route_lease.
                if ps_key and first_ep_for_sess.get(ps_key) != ep_key:
                    parent_ams_cid = first_ams_cid_for_sess.get(ps_key, ps_key)
                else:
                    parent_ams_cid = None
                if parent_ams_cid == ams_cid:
                    parent_ams_cid = None
                ams_meta[ams_cid] = (role, parent_ams_cid)
            stable_role, stable_parent_cid = ams_meta[ams_cid]

            if recorded_sleeps is not None and idx < len(recorded_sleeps):
                step_sleep = float(recorded_sleeps[idx])
                if step_sleep > 0:
                    await asyncio.sleep(step_sleep)
            elif idx > 0 and prev_sess == sess_id and args.tool_delay_s > 0:
                await asyncio.sleep(args.tool_delay_s)
            prev_sess = sess_id

            orig_req = rec.get("request") or {}
            messages = orig_req.get("messages") or []
            usage_rec = rec.get("usage") or {}
            comp_toks = max(1, int(usage_rec.get("completion_tokens") or 16))

            payload: dict[str, Any] = {
                "model": model_name,
                "messages": messages,
                "temperature": 0.0,
                "max_tokens": comp_toks,
                "ignore_eos": True,
                "stream": False,
            }
            if orig_req.get("tools"):
                payload["tools"] = orig_req["tools"]

            if args.session_aware:
                if sk not in session_sids:
                    sid = await _open_sglang_session(http, base_url, args.timeout)
                    if sid:
                        session_sids[sk] = sid
                if sk in session_sids:
                    payload["session_params"] = {"id": session_sids[sk]}

            ordinal = None
            if ams_hooks is not None:
                ordinal = ams_hooks.call_enter(
                    root_id=instance_id,
                    continuation_id=ams_cid,
                    component_id=comp_id,
                    role=stable_role,
                    parent_continuation_id=stable_parent_cid,
                )
                scope_id = session_sids.get(sk) or f"mock:{instance_id}:{ams_cid}"
                ams_hooks.scope_bound(
                    root_id=instance_id,
                    continuation_id=ams_cid,
                    component_id=comp_id,
                    scope_id=scope_id,
                    call_ordinal=ordinal,
                )

            if args.thunderagent_program_id:
                payload["extra_body"] = {"program_id": f"{instance_id}:{sess_id}"}

            req_t0 = time.monotonic()
            url = base_url.rstrip("/") + "/v1/chat/completions"
            body = ""
            status_code = 0
            for _attempt in range(3):
                try:
                    async with http.post(url, json=payload, timeout=aiohttp.ClientTimeout(total=args.timeout)) as resp:
                        body = await resp.text()
                        status_code = resp.status
                    break
                except (aiohttp.ServerDisconnectedError, aiohttp.ClientOSError):
                    if _attempt == 2:
                        raise
                    await asyncio.sleep(0.2 * (_attempt + 1))
            lat = time.monotonic() - req_t0
            if status_code != 200:
                req_fail += 1
                err_msg = f"HTTP {status_code} on {ep_key} seq={idx}: {body[:200]}"
                break
            req_ok += 1
            req_latencies.append(lat)
            resp_json = json.loads(body)
            u = resp_json.get("usage") or {}
            pt = int(u.get("prompt_tokens") or 0)
            ct = int(u.get("completion_tokens") or 0)
            c_pt = int((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            prompt_tokens += pt
            completion_tokens += ct
            cached_tokens += c_pt
            ep_stat = per_endpoint.setdefault(
                ep_key,
                {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0},
            )
            ep_stat["requests"] += 1
            ep_stat["prompt_tokens"] += pt
            ep_stat["completion_tokens"] += ct
            ep_stat["cached_prompt_tokens"] += c_pt

            is_last_turn = idx >= last_idx_for_sk.get(sk, idx)
            if ams_hooks is not None and ordinal is not None:
                ams_hooks.call_exit(
                    root_id=instance_id,
                    continuation_id=ams_cid,
                    call_ordinal=ordinal,
                    completed_context_tokens=pt + ct,
                    must_resume=not is_last_turn,
                )
            if is_last_turn:
                if args.session_aware and sk in session_sids:
                    sid_to_close = session_sids.pop(sk)
                    await _close_sglang_session(http, base_url, sid_to_close, args.timeout)
                if ams_hooks is not None and ams_cid not in closed_ams_cids:
                    decision = ams_hooks.continuation_closed(root_id=instance_id, continuation_id=ams_cid)
                    ams_hooks._publish(
                        event_kind="CONTINUATION_CLOSED",
                        source_identity={
                            "root_id": instance_id,
                            "application_id": ams_cid,
                            "scope_release": decision.scope_release,
                        },
                    )
                    closed_ams_cids.add(ams_cid)
    except Exception as exc:
        err_msg = str(exc)[:300]
    finally:
        if args.session_aware:
            for (ep_key, sess_id), sid in list(session_sids.items()):
                base_url = args.main_url if ep_key == "main-8b" else args.subagent_url
                await _close_sglang_session(http, base_url, sid, args.timeout)
                ams_cid = f"{sess_id}:{ep_key}"
                if ams_hooks is not None and ams_cid not in closed_ams_cids:
                    decision = ams_hooks.continuation_closed(root_id=instance_id, continuation_id=ams_cid)
                    ams_hooks._publish(
                        event_kind="CONTINUATION_CLOSED",
                        source_identity={
                            "root_id": instance_id,
                            "application_id": ams_cid,
                            "scope_release": decision.scope_release,
                        },
                    )
                    closed_ams_cids.add(ams_cid)
        if ams_hooks is not None:
            for ams_cid in list(ams_meta.keys()):
                if ams_cid not in closed_ams_cids:
                    decision = ams_hooks.continuation_closed(root_id=instance_id, continuation_id=ams_cid)
                    ams_hooks._publish(
                        event_kind="CONTINUATION_CLOSED",
                        source_identity={
                            "root_id": instance_id,
                            "application_id": ams_cid,
                            "scope_release": decision.scope_release,
                        },
                    )
                    closed_ams_cids.add(ams_cid)
            ams_hooks.root_closed(instance_id)
        if args.thunderagent_program_id:
            seen_pids = {f"{instance_id}:{r.get('opencode_session_id') or 'root'}" for r in requests}
            for pid in seen_pids:
                await _release_ta_program(http, args.main_url, pid)
                if args.subagent_url != args.main_url:
                    await _release_ta_program(http, args.subagent_url, pid)

    wall = time.monotonic() - t0
    return {
        "instance_id": instance_id,
        "error": err_msg,
        "wall_seconds": wall,
        "request_count": req_ok + req_fail,
        "successful_request_count": req_ok,
        "failed_request_count": req_fail,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "cached_prompt_tokens": cached_tokens,
        "req_latencies": req_latencies,
        "per_endpoint": per_endpoint,
    }


async def _run_all(args: argparse.Namespace) -> int:
    instance_ids = [
        line.strip()
        for line in args.instance_id_file.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.limit and args.limit > 0:
        instance_ids = instance_ids[: args.limit]

    ams_hooks = None
    if args.ams_publisher_config:
        from ams import AMSProgramHooks

        ams_hooks = AMSProgramHooks.from_config(
            enabled=True,
            publisher_config_path=args.ams_publisher_config,
        )

    tool_timings_map: dict[str, list[float]] = {}
    if args.tool_timings_file and Path(args.tool_timings_file).is_file():
        raw_timings = json.loads(Path(args.tool_timings_file).read_text(encoding="utf-8"))
        if isinstance(raw_timings, dict):
            instances_map = raw_timings.get("instances") if isinstance(raw_timings.get("instances"), dict) else raw_timings
            for k, v in instances_map.items():
                if isinstance(v, list):
                    tool_timings_map[str(k)] = [float(x) for x in v]

    sem = asyncio.Semaphore(args.workers)
    conn = aiohttp.TCPConnector(limit=max(64, args.workers * 4))
    run_t0 = time.monotonic()

    async def _worker(http: aiohttp.ClientSession, iid: str) -> dict[str, Any]:
        async with sem:
            trace_path = args.replay_trace / iid / "trace.json"
            if not trace_path.is_file():
                return {"instance_id": iid, "error": f"missing trace: {trace_path}", "wall_seconds": 0.0, "request_count": 0, "successful_request_count": 0, "failed_request_count": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0, "req_latencies": [], "per_endpoint": {}}
            return await _replay_one_task(
                http,
                iid,
                trace_path,
                args,
                ams_hooks=ams_hooks,
                recorded_sleeps=tool_timings_map.get(iid),
            )

    async with aiohttp.ClientSession(connector=conn) as http:
        tasks = []
        for idx, iid in enumerate(instance_ids):
            if args.task_rps and args.task_rps > 0 and idx > 0:
                target = run_t0 + idx / args.task_rps
                delay = target - time.monotonic()
                if delay > 0:
                    await asyncio.sleep(delay)
            tasks.append(asyncio.create_task(_worker(http, iid)))
        results = await asyncio.gather(*tasks)

    wall_total = time.monotonic() - run_t0
    succ = sum(1 for r in results if r["error"] is None)
    fail = len(results) - succ
    pt_tot = sum(r["prompt_tokens"] for r in results)
    ct_tot = sum(r["completion_tokens"] for r in results)
    cached_tot = sum(r["cached_prompt_tokens"] for r in results)
    req_tot = sum(r["request_count"] for r in results)
    req_ok_tot = sum(r["successful_request_count"] for r in results)
    req_fail_tot = sum(r["failed_request_count"] for r in results)
    all_req_lats = [x for r in results for x in r["req_latencies"]]
    traj_walls = [r["wall_seconds"] for r in results if r["wall_seconds"] > 0]

    per_ep: dict[str, dict[str, Any]] = {}
    for r in results:
        for ep_key, st in r["per_endpoint"].items():
            agg = per_ep.setdefault(ep_key, {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0, "cached_prompt_tokens": 0})
            for k in ("requests", "prompt_tokens", "completion_tokens", "cached_prompt_tokens"):
                agg[k] += st[k]
    for agg in per_ep.values():
        agg["cache_hit_rate"] = (agg["cached_prompt_tokens"] / agg["prompt_tokens"]) if agg["prompt_tokens"] else 0.0

    summary = {
        "schema_version": 1,
        "tool_mode": "recorded_timings" if tool_timings_map else "mock_sleep",
        "tool_delay_s": args.tool_delay_s,
        "recorded_timing_instances": sum(1 for iid in instance_ids if iid in tool_timings_map),
        "workers": args.workers,
        "wall_seconds": wall_total,
        "task_count": len(results),
        "successful_task_count": succ,
        "failed_task_count": fail,
        "tasks_per_wall_second": (len(results) / wall_total) if wall_total > 0 else 0.0,
        "request_count": req_tot,
        "successful_request_count": req_ok_tot,
        "failed_request_count": req_fail_tot,
        "prompt_tokens": pt_tot,
        "completion_tokens": ct_tot,
        "cached_prompt_tokens": cached_tot,
        "cache_hit_rate": (cached_tot / pt_tot) if pt_tot else 0.0,
        "latency_seconds": {
            "mean": (sum(all_req_lats) / len(all_req_lats)) if all_req_lats else 0.0,
            "p50": _quantile(all_req_lats, 0.50),
            "p90": _quantile(all_req_lats, 0.90),
            "p95": _quantile(all_req_lats, 0.95),
            "p99": _quantile(all_req_lats, 0.99),
        },
        "trajectory_wall_seconds": {
            "sample_count": len(traj_walls),
            "mean": (sum(traj_walls) / len(traj_walls)) if traj_walls else 0.0,
            "p50": _quantile(traj_walls, 0.50),
            "p90": _quantile(traj_walls, 0.90),
            "p95": _quantile(traj_walls, 0.95),
            "p99": _quantile(traj_walls, 0.99),
        },
        "per_endpoint": per_ep,
        "tasks": [
            {
                "instance_id": r["instance_id"],
                "error": r["error"],
                "wall_seconds": r["wall_seconds"],
                "request_count": r["request_count"],
            }
            for r in results
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    out_file = args.output_dir / "summary.json"
    out_file.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(
        f"[opencode-mock] tasks={succ}/{len(results)} wall={wall_total:.2f}s "
        f"throughput={summary['tasks_per_wall_second']:.5f} task/s "
        f"hit={summary['cache_hit_rate']*100:.2f}% -> {out_file}"
    )
    return 0 if fail == 0 else 1


def main() -> int:
    ap = argparse.ArgumentParser(description="Docker-free OpenCode causal sleep-replay client.")
    ap.add_argument("--replay-trace", type=Path, required=True)
    ap.add_argument("--instance-id-file", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--main-url", default="http://127.0.0.1:8000")
    ap.add_argument("--subagent-url", default="http://127.0.0.1:8001")
    ap.add_argument("--main-model", default="Qwen/Qwen3-8B")
    ap.add_argument("--subagent-model", default="Qwen/Qwen3-4B")
    ap.add_argument("--workers", type=int, default=100)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--task-rps", type=float, default=0.0)
    ap.add_argument("--tool-delay-s", type=float, default=0.2)
    ap.add_argument(
        "--tool-timings-file",
        default=str(REPO_ROOT / "ae" / "calibration" / "opencode_tool_timings.json"),
        help="Recorded per-request SWE-bench tool durations extracted from opencode.stdout.jsonl",
    )
    ap.add_argument("--timeout", type=float, default=14400.0)
    ap.add_argument("--session-aware", action="store_true")
    ap.add_argument("--thunderagent-program-id", action="store_true")
    ap.add_argument("--ams-publisher-config", default="")
    ap.add_argument("--main-component-id", default="opencode-parent-qwen3-8b")
    ap.add_argument("--subagent-component-id", default="opencode-child-qwen3-4b")
    args = ap.parse_args()
    return asyncio.run(_run_all(args))


if __name__ == "__main__":
    raise SystemExit(main())
