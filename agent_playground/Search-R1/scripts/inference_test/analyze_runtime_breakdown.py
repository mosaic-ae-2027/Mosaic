#!/usr/bin/env python3
"""Summarize Search-R1, Faiss, and InfUMA runtime-scaling traces.

The script is intentionally dependency-free so it can be run on archived
experiment folders without recreating the training/inference environment.
It reports:

* Search-R1 end-to-end latency breakdown from records.jsonl.
* Faiss queue/search/postprocess breakdown from Faiss JSONL traces.
* InfUMA runtime-scaling implementation overhead from paired shrink/expand
  ScalingEvents in memory_stats.jsonl.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple


BYTES_PER_GIB = 1024 ** 3


def _read_jsonl(path: Path) -> Iterable[Dict[str, Any]]:
    with path.open("r", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
            except json.JSONDecodeError:
                continue
            if isinstance(obj, dict):
                yield obj


def _mean(values: Sequence[float]) -> Optional[float]:
    if not values:
        return None
    return sum(values) / len(values)


def _percentile(values: Sequence[float], pct: float) -> Optional[float]:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * pct / 100.0
    lo = int(math.floor(rank))
    hi = int(math.ceil(rank))
    if lo == hi:
        return ordered[lo]
    frac = rank - lo
    return ordered[lo] * (1.0 - frac) + ordered[hi] * frac


def _fmt(value: Optional[float], digits: int = 2) -> str:
    if value is None:
        return "n/a"
    return f"{value:.{digits}f}"


def _infer_rps(path: Path, summary: Optional[Dict[str, Any]] = None) -> str:
    if summary is not None:
        cfg = summary.get("config") or {}
        if "rps" in cfg:
            return str(cfg["rps"])
    match = re.search(r"rps(-?\d+(?:\.\d+)?)", str(path))
    return match.group(1) if match else "unknown"


def _sort_rps_key(item: Tuple[str, Any]) -> Tuple[float, str]:
    rps = item[0]
    try:
        return (float(rps), rps)
    except ValueError:
        return (float("inf"), rps)


def _load_summary_for_records(records_path: Path) -> Optional[Dict[str, Any]]:
    summary_path = records_path.with_name("summary.json")
    if not summary_path.exists():
        return None
    try:
        return json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception:
        return None


def summarize_records(paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    grouped: Dict[str, Dict[str, Any]] = {}
    for path in paths:
        summary = _load_summary_for_records(path)
        rps = _infer_rps(path, summary)
        latencies: List[float] = []
        llm_times: List[float] = []
        retrieval_times: List[float] = []
        residual_times: List[float] = []
        searches: List[float] = []
        step_llm_times: List[float] = []
        step_retrieval_times: List[float] = []
        failures: Counter[str] = Counter()
        success = 0
        total = 0

        for obj in _read_jsonl(path):
            total += 1
            if obj.get("success"):
                success += 1
            else:
                failures[str(obj.get("failure_reason") or "unknown")] += 1
            latency = float(obj.get("latency_ms") or 0.0)
            llm_time = float(obj.get("llm_time_ms") or 0.0)
            retrieval_time = float(obj.get("retrieval_time_ms") or 0.0)
            if latency > 0:
                latencies.append(latency)
            llm_times.append(llm_time)
            retrieval_times.append(retrieval_time)
            residual_times.append(max(0.0, latency - llm_time - retrieval_time))
            searches.append(float(obj.get("num_searches") or 0.0))

            for turn in obj.get("trace_turns") or []:
                step_llm_times.append(float(turn.get("step_llm_time_ms") or 0.0))
                step_retrieval_times.append(
                    float(turn.get("step_retrieval_time_ms") or 0.0)
                )

        grouped[rps] = {
            "path": str(path),
            "count": total,
            "success": success,
            "success_rate": success / total if total else None,
            "failure_reasons": dict(failures),
            "latency_ms": _summary(latencies),
            "llm_time_ms": _summary(llm_times),
            "retrieval_time_ms": _summary(retrieval_times),
            "residual_time_ms": _summary(residual_times),
            "num_searches": _summary(searches),
            "step_llm_time_ms": _summary(step_llm_times),
            "step_retrieval_time_ms": _summary(step_retrieval_times),
        }
    return grouped


def _summary(values: Sequence[float]) -> Dict[str, Optional[float]]:
    return {
        "count": float(len(values)),
        "avg": _mean(values),
        "p50": _percentile(values, 50),
        "p90": _percentile(values, 90),
        "p99": _percentile(values, 99),
        "max": max(values) if values else None,
    }


def summarize_faiss(paths: Sequence[Path]) -> Dict[str, Dict[str, Any]]:
    groups: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    search_paths: Dict[str, Counter[str]] = defaultdict(Counter)
    for path in paths:
        rps = _infer_rps(path)
        for obj in _read_jsonl(path):
            latency = obj.get("latency_us") or {}
            timing = obj.get("batch_timing_us") or {}
            scheduler = obj.get("scheduler") or {}
            search = obj.get("search") or {}
            groups[rps]["total_ms"].append(float(latency.get("total_us") or 0.0) / 1000.0)
            groups[rps]["queue_wait_ms"].append(
                float(latency.get("queue_wait_us") or 0.0) / 1000.0
            )
            groups[rps]["processing_ms"].append(
                float(latency.get("processing_us") or 0.0) / 1000.0
            )
            groups[rps]["encode_ms"].append(float(timing.get("encode_us") or 0.0) / 1000.0)
            groups[rps]["search_ms"].append(float(timing.get("search_us") or 0.0) / 1000.0)
            groups[rps]["postprocess_ms"].append(
                float(timing.get("postprocess_us") or 0.0) / 1000.0
            )
            groups[rps]["batch_size"].append(float(timing.get("batch_size") or 0.0))
            groups[rps]["pending_at_step"].append(
                float(scheduler.get("pending_at_step") or 0.0)
            )
            groups[rps]["gpu_probe_fraction"].append(
                float(search.get("gpu_probe_fraction") or 0.0)
            )
            search_paths[rps][str(search.get("search_path") or "unknown")] += 1

    result: Dict[str, Dict[str, Any]] = {}
    for rps, metrics in groups.items():
        result[rps] = {
            name: _summary(values) for name, values in sorted(metrics.items())
        }
        result[rps]["search_path_counts"] = dict(search_paths[rps])
    return result


@dataclass
class ScalingPair:
    start_ts: datetime
    end_ts: datetime
    shrink_component: str
    expand_component: str
    move_bytes: int
    strategy: str
    reason: str
    objective_delta: Optional[float]
    relative_gain: Optional[float]
    faiss_budget_before: Optional[float]
    kv_budget_before: Optional[float]
    faiss_budget_after: Optional[float]
    kv_budget_after: Optional[float]

    @property
    def overhead_s(self) -> float:
        return max(0.0, (self.end_ts - self.start_ts).total_seconds())


def _event_key(metadata: Dict[str, Any]) -> str:
    return json.dumps(metadata, sort_keys=True, separators=(",", ":"))


def summarize_infuma(trace_dir_or_file: Optional[Path]) -> Dict[str, Any]:
    if trace_dir_or_file is None:
        return {}
    memory_path = trace_dir_or_file
    if trace_dir_or_file.is_dir():
        memory_path = trace_dir_or_file / "memory_stats.jsonl"
    if not memory_path.exists():
        return {"error": f"missing memory_stats.jsonl: {memory_path}"}

    groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    events: List[Dict[str, Any]] = []
    failures: Counter[str] = Counter()
    for obj in _read_jsonl(memory_path):
        if obj.get("event_type") != "runtime_adjust":
            continue
        metadata = obj.get("decision_metadata") or {}
        if not isinstance(metadata, dict):
            metadata = {}
        obj["_ts"] = datetime.fromisoformat(str(obj["timestamp"]))
        obj["_metadata"] = metadata
        groups[_event_key(metadata)].append(obj)
        events.append(obj)
        if not obj.get("success"):
            failures[str(obj.get("reason") or "unknown")] += 1

    pairs: List[ScalingPair] = []
    directions: List[str] = []
    for grouped_events in groups.values():
        shrink_events = [e for e in grouped_events if e.get("reason") == "shrink_success"]
        expand_events = [e for e in grouped_events if e.get("reason") == "expand_success"]
        if not shrink_events or not expand_events:
            continue
        start = min(e["_ts"] for e in shrink_events)
        end = max(e["_ts"] for e in expand_events)
        md = grouped_events[0]["_metadata"]
        shrink_component = str(md.get("shrink_component") or shrink_events[0].get("component_name"))
        expand_component = str(md.get("expand_component") or expand_events[0].get("component_name"))
        move_bytes = int(md.get("move_bytes") or abs(int(expand_events[0].get("bytes_changed") or 0)))
        directions.append(expand_component)
        budgets = _budget_before_after(md, shrink_component, expand_component, move_bytes)
        pairs.append(
            ScalingPair(
                start_ts=start,
                end_ts=end,
                shrink_component=shrink_component,
                expand_component=expand_component,
                move_bytes=move_bytes,
                strategy=str(md.get("strategy") or grouped_events[0].get("strategy") or ""),
                reason=str(grouped_events[0].get("reason") or ""),
                objective_delta=_as_float(md.get("objective_delta")),
                relative_gain=_as_float(md.get("relative_objective_gain")),
                faiss_budget_before=budgets.get("faiss_before"),
                kv_budget_before=budgets.get("kv_before"),
                faiss_budget_after=budgets.get("faiss_after"),
                kv_budget_after=budgets.get("kv_after"),
            )
        )

    pairs.sort(key=lambda item: item.start_ts)
    overheads = [p.overhead_s for p in pairs]
    move_gib = [p.move_bytes / BYTES_PER_GIB for p in pairs]
    direction_flips = sum(
        1 for prev, cur in zip(directions, directions[1:]) if prev != cur
    )
    wall_s = None
    overhead_ratio = None
    if events:
        wall_s = max(0.0, (max(e["_ts"] for e in events) - min(e["_ts"] for e in events)).total_seconds())
        overhead_ratio = sum(overheads) / wall_s if wall_s > 0 else None

    faiss_budgets = [p.faiss_budget_after for p in pairs if p.faiss_budget_after is not None]
    kv_budgets = [p.kv_budget_after for p in pairs if p.kv_budget_after is not None]
    budget_summary = _budget_summary(pairs)
    return {
        "memory_path": str(memory_path),
        "runtime_event_count": len(events),
        "paired_move_count": len(pairs),
        "failed_runtime_events": dict(failures),
        "strategies": dict(Counter(p.strategy for p in pairs if p.strategy)),
        "direction_counts": dict(Counter(p.expand_component for p in pairs)),
        "direction_flips": direction_flips,
        "wall_time_s": wall_s,
        "implementation_overhead_s": _summary(overheads),
        "implementation_overhead_ratio": overhead_ratio,
        "move_gib": _summary(move_gib),
        "budget_gib": budget_summary,
        "faiss_budget_after_gib": _summary(faiss_budgets),
        "kv_budget_after_gib": _summary(kv_budgets),
        "pairs": [
            {
                "start": p.start_ts.isoformat(),
                "end": p.end_ts.isoformat(),
                "overhead_s": p.overhead_s,
                "shrink_component": p.shrink_component,
                "expand_component": p.expand_component,
                "move_gib": p.move_bytes / BYTES_PER_GIB,
                "objective_delta": p.objective_delta,
                "relative_gain": p.relative_gain,
                "faiss_budget_before_gib": p.faiss_budget_before,
                "kv_budget_before_gib": p.kv_budget_before,
                "faiss_budget_after_gib": p.faiss_budget_after,
                "kv_budget_after_gib": p.kv_budget_after,
            }
            for p in pairs
        ],
    }


def _as_float(value: Any) -> Optional[float]:
    try:
        if value is None:
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _budget_before_after(
    metadata: Dict[str, Any],
    shrink_component: str,
    expand_component: str,
    move_bytes: int,
) -> Dict[str, Optional[float]]:
    shrink_current = metadata.get("shrink_current_budget")
    expand_current = metadata.get("expand_current_budget")
    try:
        shrink_before = int(shrink_current) / BYTES_PER_GIB
        expand_before = int(expand_current) / BYTES_PER_GIB
    except (TypeError, ValueError):
        return {}

    shrink_after = shrink_before - (move_bytes / BYTES_PER_GIB)
    expand_after = expand_before + (move_bytes / BYTES_PER_GIB)

    budgets: Dict[str, Optional[float]] = {
        "faiss_before": None,
        "kv_before": None,
        "faiss_after": None,
        "kv_after": None,
    }
    if shrink_component.startswith("faiss"):
        budgets["faiss_before"] = shrink_before
        budgets["faiss_after"] = shrink_after
    elif shrink_component.startswith("kv") or "kvcached" in shrink_component:
        budgets["kv_before"] = shrink_before
        budgets["kv_after"] = shrink_after
    if expand_component.startswith("faiss"):
        budgets["faiss_before"] = expand_before
        budgets["faiss_after"] = expand_after
    elif expand_component.startswith("kv") or "kvcached" in expand_component:
        budgets["kv_before"] = expand_before
        budgets["kv_after"] = expand_after
    return budgets


def _budget_summary(pairs: Sequence[ScalingPair]) -> Dict[str, Dict[str, Optional[float]]]:
    if not pairs:
        return {}

    first = pairs[0]
    last = pairs[-1]

    def snapshot(faiss: Optional[float], kv: Optional[float]) -> Dict[str, Optional[float]]:
        total = None
        if faiss is not None and kv is not None:
            total = faiss + kv
        return {
            "faiss": faiss,
            "kvcached": kv,
            "total": total,
        }

    return {
        "initial": snapshot(first.faiss_budget_before, first.kv_budget_before),
        "final": snapshot(last.faiss_budget_after, last.kv_budget_after),
    }


def summarize_serving(trace_dir_or_file: Optional[Path]) -> Dict[str, Any]:
    if trace_dir_or_file is None:
        return {}
    serving_path = trace_dir_or_file
    if trace_dir_or_file.is_dir():
        serving_path = trace_dir_or_file / "serving_stats.jsonl"
    if not serving_path.exists():
        return {"error": f"missing serving_stats.jsonl: {serving_path}"}

    metrics: Dict[str, Dict[str, List[float]]] = defaultdict(lambda: defaultdict(list))
    for obj in _read_jsonl(serving_path):
        comp = str(obj.get("component_name") or "unknown")
        metrics[comp]["arrival_rate_rps"].append(float(obj.get("arrival_rate_rps") or 0.0))
        metrics[comp]["throughput_rps"].append(float(obj.get("throughput_rps") or 0.0))
        metrics[comp]["latency_ms"].append(float(obj.get("avg_batch_latency_us") or 0.0) / 1000.0)
        metrics[comp]["pending_count"].append(float(obj.get("pending_count") or 0.0))

    return {
        comp: {name: _summary(values) for name, values in sorted(comp_metrics.items())}
        for comp, comp_metrics in sorted(metrics.items())
    }


def render_markdown(report: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append("# Runtime Scaling Overhead and Trace Breakdown")
    lines.append("")
    lines.append("Generated by `analyze_runtime_breakdown.py`.")
    lines.append("")

    metadata = report.get("metadata") or {}
    if metadata:
        lines.append("## Report Inputs")
        lines.append("")
        lines.append(f"- Generated at UTC: {metadata.get('generated_at_utc', 'n/a')}")
        lines.append(f"- Search-R1 records files: {len(metadata.get('records_files') or [])}")
        lines.append(f"- Faiss trace files: {len(metadata.get('faiss_files') or [])}")
        lines.append(f"- InfUMA trace: {metadata.get('infuma_trace') or 'n/a'}")
        lines.append("")

    records = report.get("records") or {}
    if records:
        lines.append("## Search-R1 Request Breakdown")
        lines.append("")
        lines.append(
            "| RPS | count | success | avg latency ms | p99 latency ms | avg LLM ms | avg retrieval ms | avg residual ms | avg searches | failures |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for rps, data in sorted(records.items(), key=_sort_rps_key):
            failures = data.get("failure_reasons") or {}
            failure_text = ", ".join(f"{k}:{v}" for k, v in sorted(failures.items())) or "-"
            lines.append(
                "| {rps} | {count} | {succ} | {avg} | {p99} | {llm} | {ret} | {res} | {searches} | {failures} |".format(
                    rps=rps,
                    count=int(data.get("count") or 0),
                    succ=_fmt(data.get("success_rate"), 3),
                    avg=_fmt((data.get("latency_ms") or {}).get("avg")),
                    p99=_fmt((data.get("latency_ms") or {}).get("p99")),
                    llm=_fmt((data.get("llm_time_ms") or {}).get("avg")),
                    ret=_fmt((data.get("retrieval_time_ms") or {}).get("avg")),
                    res=_fmt((data.get("residual_time_ms") or {}).get("avg")),
                    searches=_fmt((data.get("num_searches") or {}).get("avg")),
                    failures=failure_text,
                )
            )
        lines.append("")

    infuma = report.get("infuma") or {}
    if infuma:
        lines.append("## InfUMA Runtime Scaling Overhead")
        lines.append("")
        overhead = infuma.get("implementation_overhead_s") or {}
        move = infuma.get("move_gib") or {}
        lines.append(f"- Runtime events: {infuma.get('runtime_event_count', 0)}")
        lines.append(f"- Paired shrink/expand moves: {infuma.get('paired_move_count', 0)}")
        lines.append(f"- Strategies: {infuma.get('strategies', {})}")
        lines.append(f"- Direction counts: {infuma.get('direction_counts', {})}")
        lines.append(f"- Direction flips: {infuma.get('direction_flips', 0)}")
        lines.append(
            "- Implementation overhead: avg={avg}s p90={p90}s p99={p99}s max={maxv}s total_ratio={ratio}".format(
                avg=_fmt(overhead.get("avg"), 4),
                p90=_fmt(overhead.get("p90"), 4),
                p99=_fmt(overhead.get("p99"), 4),
                maxv=_fmt(overhead.get("max"), 4),
                ratio=_fmt(infuma.get("implementation_overhead_ratio"), 4),
            )
        )
        lines.append(
            "- Move size: avg={avg}GiB p99={p99}GiB max={maxv}GiB".format(
                avg=_fmt(move.get("avg"), 3),
                p99=_fmt(move.get("p99"), 3),
                maxv=_fmt(move.get("max"), 3),
            )
        )
        budget = infuma.get("budget_gib") or {}
        initial_budget = budget.get("initial") or {}
        final_budget = budget.get("final") or {}
        if initial_budget:
            lines.append(
                "- Initial budget: Faiss={faiss}GiB KV={kv}GiB total={total}GiB".format(
                    faiss=_fmt(initial_budget.get("faiss"), 3),
                    kv=_fmt(initial_budget.get("kvcached"), 3),
                    total=_fmt(initial_budget.get("total"), 3),
                )
            )
        if final_budget:
            lines.append(
                "- Final budget: Faiss={faiss}GiB KV={kv}GiB total={total}GiB".format(
                    faiss=_fmt(final_budget.get("faiss"), 3),
                    kv=_fmt(final_budget.get("kvcached"), 3),
                    total=_fmt(final_budget.get("total"), 3),
                )
            )
        if infuma.get("failed_runtime_events"):
            lines.append(f"- Failed runtime events: {infuma['failed_runtime_events']}")
        lines.append("")
        pairs = infuma.get("pairs") or []
        if pairs:
            lines.append("| start | expand | shrink | move GiB | overhead s | Faiss GiB after | KV GiB after | gain |")
            lines.append("| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |")
            for pair in pairs[:40]:
                lines.append(
                    "| {start} | {expand} | {shrink} | {move} | {overhead} | {faiss} | {kv} | {gain} |".format(
                        start=str(pair["start"]).split("T")[-1],
                        expand=pair["expand_component"],
                        shrink=pair["shrink_component"],
                        move=_fmt(pair["move_gib"], 3),
                        overhead=_fmt(pair["overhead_s"], 4),
                        faiss=_fmt(pair.get("faiss_budget_after_gib"), 3),
                        kv=_fmt(pair.get("kv_budget_after_gib"), 3),
                        gain=_fmt(pair.get("relative_gain"), 4),
                    )
                )
            if len(pairs) > 40:
                lines.append(f"| ... | ... | ... | ... | ... | ... | ... | {len(pairs) - 40} more |")
            lines.append("")

    serving = report.get("serving") or {}
    if serving:
        lines.append("## Serving Stats Breakdown")
        lines.append("")
        lines.append("| component | avg arrival rps | avg throughput rps | p99 latency ms | max pending |")
        lines.append("| --- | ---: | ---: | ---: | ---: |")
        for comp, data in sorted(serving.items()):
            lines.append(
                "| {comp} | {arr} | {thr} | {lat} | {pending} |".format(
                    comp=comp,
                    arr=_fmt((data.get("arrival_rate_rps") or {}).get("avg")),
                    thr=_fmt((data.get("throughput_rps") or {}).get("avg")),
                    lat=_fmt((data.get("latency_ms") or {}).get("p99")),
                    pending=_fmt((data.get("pending_count") or {}).get("max"), 0),
                )
            )
        lines.append("")

    faiss = report.get("faiss") or {}
    if faiss:
        lines.append("## Faiss Trace Breakdown")
        lines.append("")
        lines.append(
            "| RPS | avg total ms | avg queue ms | avg encode ms | avg search ms | avg post ms | p99 total ms | avg GPU probe fraction | search paths |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |")
        for rps, data in sorted(faiss.items(), key=_sort_rps_key):
            lines.append(
                "| {rps} | {total} | {queue} | {enc} | {search} | {post} | {p99} | {gpu} | {paths} |".format(
                    rps=rps,
                    total=_fmt((data.get("total_ms") or {}).get("avg")),
                    queue=_fmt((data.get("queue_wait_ms") or {}).get("avg")),
                    enc=_fmt((data.get("encode_ms") or {}).get("avg")),
                    search=_fmt((data.get("search_ms") or {}).get("avg")),
                    post=_fmt((data.get("postprocess_ms") or {}).get("avg")),
                    p99=_fmt((data.get("total_ms") or {}).get("p99")),
                    gpu=_fmt((data.get("gpu_probe_fraction") or {}).get("avg"), 3),
                    paths=data.get("search_path_counts") or {},
                )
            )
        lines.append("")

    return "\n".join(lines).rstrip() + "\n"


def expand_paths(patterns: Sequence[str]) -> List[Path]:
    paths: List[Path] = []
    for pattern in patterns:
        matches = glob.glob(pattern)
        if matches:
            paths.extend(Path(m) for m in matches)
        else:
            p = Path(pattern)
            if p.exists():
                paths.append(p)
    return sorted(set(paths))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records-glob",
        action="append",
        default=[],
        help="Glob or path for Search-R1 records.jsonl. May be repeated.",
    )
    parser.add_argument(
        "--faiss-glob",
        action="append",
        default=[],
        help="Glob or path for Faiss JSONL traces. May be repeated.",
    )
    parser.add_argument(
        "--infuma-trace",
        type=Path,
        default=None,
        help="InfUMA trace directory or memory_stats.jsonl path.",
    )
    parser.add_argument("--out-md", type=Path, default=None, help="Markdown output path.")
    parser.add_argument("--out-json", type=Path, default=None, help="JSON output path.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    records_paths = expand_paths(args.records_glob)
    faiss_paths = expand_paths(args.faiss_glob)

    report = {
        "metadata": {
            "generated_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z"),
            "records_files": [str(path) for path in records_paths],
            "faiss_files": [str(path) for path in faiss_paths],
            "infuma_trace": str(args.infuma_trace) if args.infuma_trace else None,
        },
        "records": summarize_records(records_paths),
        "infuma": summarize_infuma(args.infuma_trace),
        "serving": summarize_serving(args.infuma_trace),
        "faiss": summarize_faiss(faiss_paths),
    }

    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(
            json.dumps(report, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    markdown = render_markdown(report)
    if args.out_md:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(markdown, encoding="utf-8")
    else:
        print(markdown)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
