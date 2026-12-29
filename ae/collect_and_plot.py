#!/usr/bin/env python3
"""Collect ASPLOS '27 AE results and generate paper-styled tables & figures.

Scans:
  1. `results/ae/main_exp/<workload>/<run-dir>/` across all 10 paper configs:
     - Multi-component (Fig. 8, 10, 11): search_r1_4090, search_r1, deep_research, opencode
     - Single-component (Fig. 9, 12, 13): bfcl_qwen4b, bfcl, bfcl_llama70b,
       mini_swe_qwen4b, mini_swe, mini_swe_llama70b
  2. `results/ae/main_exp/opencode/*/*/runtime/multi-engine-telemetry.jsonl` (Fig. 14b)
  3. `results/ae/microbench/faiss_hit_tail/<run-dir>/figures/normalized_summary.csv` (Fig. 14a)
  4. `results/ae/microbench/sensitivity/<workload>/<run-dir>/` (Fig. 14c)
  5. `results/ae/ablation/<workload>/<run-dir>/` (Fig. 15)

Outputs under `<out-dir>` (default: `results/ae/plots/`), in PDF, SVG, and PNG:
  - `ae_main_exp_summary.{csv,md}`
  - `ae_multi_comp_throughput.{pdf,svg,png}`      (Fig. 8)
  - `ae_single_comp_throughput.{pdf,svg,png}`     (Fig. 9)
  - `ae_online_latency_multi.{pdf,svg,png}`       (Fig. 10)
  - `ae_online_latency_opencode.{pdf,svg,png}`    (Fig. 11)
  - `ae_online_latency_single.{pdf,svg,png}`      (Fig. 12)
  - `ae_prefix_hit_rate_vs_rps.{pdf,svg,png}`     (Fig. 13)
  - `ae_faiss_hit_tail_summary.{csv,md}` & `ae_faiss_hit_tail.{pdf,svg,png}` (Fig. 14a)
  - `ae_budget_dynamics.{pdf,svg,png}`            (Fig. 14b)
  - `ae_sensitivity_summary.{csv,md}` & `ae_sensitivity.{pdf,svg,png}`       (Fig. 14c)
  - `ae_ablation_summary.{csv,md}` & `ae_ablation.{pdf,svg,png}`             (Fig. 15)
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from plot_style import (  # noqa: E402
    ANNOTATION_SIZE,
    SYSTEM_LABELS,
    SYSTEM_ORDER,
    COMPACT_SYSTEM_LABELS,
    LABEL_SIZE,
    LEGEND_SIZE,
    LINE_STYLES,
    SINGLE_COL_WIDTH,
    TICK_SIZE,
    TITLE_SIZE,
    bar_fill_color,
    bar_style,
    configure_paper_style,
    line_plot_kwargs,
    save_figure,
    short_number,
    style_axes,
)


MULTI_COMP_WORKLOADS = ["search_r1_4090", "search_r1", "deep_research", "opencode"]
SINGLE_COMP_WORKLOADS = [
    "bfcl_qwen4b", "bfcl", "bfcl_llama70b",
    "mini_swe_qwen4b", "mini_swe", "mini_swe_llama70b",
]

WORKLOAD_LABELS = {
    "search_r1_4090": "Search-R1 (Q-4B, 4090)",
    "search_r1": "Search-R1 (L-70B, 4xA800)",
    "deep_research": "Deep Research (L-70B, 4xA800)",
    "opencode": "OpenCode (Q-8B+4B, 1xA800)",
    "bfcl_qwen4b": "BFCL (Q-4B, 4090)",
    "bfcl": "BFCL (Q-32B, 2xA800)",
    "bfcl_llama70b": "BFCL (L-70B, 4xA800)",
    "mini_swe_qwen4b": "mini-swe-agent (Q-4B, 4090)",
    "mini_swe": "mini-swe-agent (Q-32B, 2xA800)",
    "mini_swe_llama70b": "mini-swe-agent (L-70B, 4xA800)",
}

ABLATION_ORDER = ["naive", "l", "la", "g", "ga", "lg", "full"]
ABLATION_LABELS = {
    "naive": "naive",
    "l": "+L",
    "la": "+LA",
    "g": "+G",
    "ga": "+GA",
    "lg": "+LG",
    "full": "Full",
}


def _parse_run_dir_meta(run_dir_name: str) -> Tuple[str, str]:
    m = re.search(
        r"-(mosaic|sglang|vllm|continuum|ta|hedrarag|vectorliterag|prism)-(smoke|burst|online|full)$",
        run_dir_name,
    )
    if m:
        return m.group(1), m.group(2)
    return "unknown", "unknown"


def _normalize_rps_label(raw: str) -> Tuple[str, Optional[float]]:
    s = raw.strip().lower().replace("p", ".")
    if s in ("inf", "burst", "-1", "-1.0", "0", "0.0", ""):
        return "burst", None
    try:
        val = float(s)
        if val <= 0:
            return "burst", None
        return f"{val:g}", val
    except ValueError:
        return raw, None


def _parse_retrieval_summary(workload: str, run_dir: Path, system: str, mode: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for summary_path in sorted(run_dir.glob("rps-*/workload/summary.json")):
        rps_raw = summary_path.parent.parent.name.removeprefix("rps-")
        data = json.loads(summary_path.read_text(encoding="utf-8"))
        cfg = data.get("config") or {}
        lat = data.get("latency_ms") or {}
        usage = data.get("llm_usage") or {}
        rps_label, rps_num = _normalize_rps_label(str(cfg.get("rps", rps_raw)))
        rows.append({
            "workload": workload,
            "system": system,
            "mode": mode,
            "run_dir": run_dir.name,
            "rps_label": rps_label,
            "rps": rps_num,
            "tasks_total": int(data.get("count") or 0),
            "tasks_success": int(data.get("success") or 0),
            "elapsed_s": data.get("elapsed_s"),
            "throughput_task_s": data.get("throughput_rps"),
            "avg_latency_s": (float(lat["avg"]) / 1000.0) if lat.get("avg") is not None else None,
            "p90_latency_s": (float(lat["p90"]) / 1000.0) if lat.get("p90") is not None else None,
            "prefix_hit_rate": usage.get("global_prefix_cache_hit_rate"),
            "source_file": str(summary_path),
        })
    return rows


def _opencode_summary_to_row(
    summary_path: Path, run_dir_name: str, system: str, mode: str, rps_raw: str, workload: str = "opencode"
) -> Dict[str, Any]:
    data = json.loads(summary_path.read_text(encoding="utf-8"))
    traj = data.get("trajectory_wall_seconds") or {}
    rps_label, rps_num = _normalize_rps_label(rps_raw)
    return {
        "workload": workload,
        "system": system,
        "mode": mode,
        "run_dir": run_dir_name,
        "rps_label": rps_label,
        "rps": rps_num,
        "tasks_total": int(data.get("task_count") or 0),
        "tasks_success": int(data.get("successful_task_count") or 0),
        "elapsed_s": data.get("wall_seconds"),
        "throughput_task_s": data.get("tasks_per_wall_second"),
        "avg_latency_s": traj.get("mean"),
        "p90_latency_s": traj.get("p90"),
        "prefix_hit_rate": data.get("cache_hit_rate"),
        "source_file": str(summary_path),
    }


def _parse_opencode_run(run_dir: Path, system: str, mode: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    seen_sources = set()

    for summary_path in sorted(run_dir.glob("rps-*/summary.json")):
        seen_sources.add(str(summary_path.resolve()))
        rps_raw = summary_path.parent.name.removeprefix("rps-")
        rows.append(_opencode_summary_to_row(summary_path, run_dir.name, system, mode, rps_raw))

    for runner_log in sorted(run_dir.glob("rps-*/case-runner.log")):
        text = runner_log.read_text(encoding="utf-8", errors="ignore")
        m_out = re.search(r"OUTPUT_DIR=(\S+)", text)
        m_rps = re.search(r"TASK_RPS=(\S+)", text)
        if not m_out:
            continue
        summary_path = Path(m_out.group(1)) / "summary.json"
        if not summary_path.is_file() or str(summary_path.resolve()) in seen_sources:
            continue
        seen_sources.add(str(summary_path.resolve()))
        rps_raw = m_rps.group(1) if m_rps else runner_log.parent.name.removeprefix("rps-").split("-")[0]
        rows.append(_opencode_summary_to_row(summary_path, run_dir.name, system, mode, rps_raw))

    return rows


def _parse_bfcl_run(run_dir: Path, system: str, mode: str, workload: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for log_path in sorted(run_dir.glob("rps-*/bfcl.log")):
        rps_raw = log_path.parent.name.removeprefix("rps-")
        text = log_path.read_text(encoding="utf-8", errors="ignore")
        m_tasks = re.search(r"Completed tasks:\s*(\d+)", text)
        m_tp = re.search(r"Task throughput:\s*([0-9.eE+-]+)\s*task/s", text)
        m_avg = re.search(r"Average task latency:\s*([0-9.eE+-]+)\s*s", text)
        m_p90 = re.search(r"P90 task latency:\s*([0-9.eE+-]+)\s*s", text)
        m_hit = re.search(r"Prefix cache hit rate[^:]*:\s*([0-9.eE+-]+)%", text)
        m_dur = re.search(r"Total benchmark duration:\s*([0-9.eE+-]+)\s*s", text)
        if not m_tasks:
            continue
        rps_label, rps_num = _normalize_rps_label(rps_raw)
        rows.append({
            "workload": workload,
            "system": system,
            "mode": mode,
            "run_dir": run_dir.name,
            "rps_label": rps_label,
            "rps": rps_num,
            "tasks_total": int(m_tasks.group(1)),
            "tasks_success": int(m_tasks.group(1)),
            "elapsed_s": float(m_dur.group(1)) if m_dur else None,
            "throughput_task_s": float(m_tp.group(1)) if m_tp else None,
            "avg_latency_s": float(m_avg.group(1)) if m_avg else None,
            "p90_latency_s": float(m_p90.group(1)) if m_p90 else None,
            "prefix_hit_rate": (float(m_hit.group(1)) / 100.0) if m_hit else None,
            "source_file": str(log_path),
        })
    return rows


def _parse_mini_swe_run(run_dir: Path, system: str, mode: str, workload: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    for metrics_path in sorted(run_dir.glob("rps-*/run_request_metrics.json")):
        rps_raw = metrics_path.parent.name.removeprefix("rps-")
        data = json.loads(metrics_path.read_text(encoding="utf-8"))
        summary = data.get("summary") or {}
        run_info = data.get("run") or {}
        req_summary = data.get("request_summary") or {}
        completed = int(summary.get("instance_count") or 0)
        if completed <= 0:
            continue
        rps_label, rps_num = _normalize_rps_label(rps_raw)
        rows.append({
            "workload": workload,
            "system": system,
            "mode": mode,
            "run_dir": run_dir.name,
            "rps_label": rps_label,
            "rps": rps_num,
            "tasks_total": int(run_info.get("task_count") or completed),
            "tasks_success": completed,
            "elapsed_s": run_info.get("wall_time_s"),
            "throughput_task_s": summary.get("throughput_instances_per_s"),
            "avg_latency_s": summary.get("avg_latency_s"),
            "p90_latency_s": summary.get("p90_latency_s"),
            "prefix_hit_rate": (
                req_summary["weighted_cache_hit_rate"]
                if req_summary.get("weighted_cache_hit_rate") is not None
                else req_summary.get("avg_cache_hit_rate")
            ),
            "source_file": str(metrics_path),
        })
    return rows


def collect_all(results_root: Path, include_smoke: bool) -> List[Dict[str, Any]]:
    main_dir = results_root / "main_exp"
    rows: List[Dict[str, Any]] = []
    if not main_dir.is_dir():
        return rows

    for workload in WORKLOAD_LABELS:
        wl_dir = main_dir / workload
        if not wl_dir.is_dir():
            continue
        for run_dir in sorted(p for p in wl_dir.iterdir() if p.is_dir()):
            system, mode = _parse_run_dir_meta(run_dir.name)
            if not include_smoke and mode == "smoke":
                continue
            if workload in ("search_r1", "search_r1_4090", "deep_research"):
                parsed = _parse_retrieval_summary(workload, run_dir, system, mode)
            elif workload == "opencode":
                parsed = _parse_opencode_run(run_dir, system, mode)
            elif workload in ("bfcl", "bfcl_qwen4b", "bfcl_llama70b"):
                parsed = _parse_bfcl_run(run_dir, system, mode, workload=workload)
            elif workload in ("mini_swe", "mini_swe_qwen4b", "mini_swe_llama70b"):
                parsed = _parse_mini_swe_run(run_dir, system, mode, workload=workload)
            else:
                parsed = []
            src_tag = "measured (smoke)" if mode == "smoke" else "measured"
            for r in parsed:
                r["data_source"] = src_tag
                rows.append(r)
    return rows


def _opt_float(val: Any) -> Optional[float]:
    if val is None or val == "":
        return None
    try:
        return float(val)
    except (TypeError, ValueError):
        return None


def load_reference_main_rows(reference_dir: Optional[Path]) -> List[Dict[str, Any]]:
    if reference_dir is None:
        return []
    csv_path = reference_dir / "ae_main_exp_summary.csv"
    if not csv_path.is_file():
        return []
    rows: List[Dict[str, Any]] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for raw in csv.DictReader(f):
            rps_label, rps_num = _normalize_rps_label(str(raw.get("rps_label") or ""))
            rows.append({
                "workload": raw["workload"],
                "system": raw.get("system") or raw.get("arm"),
                "mode": raw["mode"],
                "run_dir": raw.get("run_dir", "reference"),
                "rps_label": rps_label,
                "rps": rps_num,
                "tasks_total": int(float(raw.get("tasks_total") or 0)),
                "tasks_success": int(float(raw.get("tasks_success") or 0)),
                "elapsed_s": _opt_float(raw.get("elapsed_s")),
                "throughput_task_s": _opt_float(raw.get("throughput_task_s")),
                "avg_latency_s": _opt_float(raw.get("avg_latency_s")),
                "p90_latency_s": _opt_float(raw.get("p90_latency_s")),
                "prefix_hit_rate": _opt_float(raw.get("prefix_hit_rate")),
                "source_file": str(csv_path),
                "data_source": "reference",
            })
    return rows


def _natural_run_dir_key(row: Dict[str, Any]) -> List[Any]:
    is_non_smoke = 0 if row.get("mode") == "smoke" else 1
    name = row["run_dir"]
    return [is_non_smoke] + [int(tok) if tok.isdigit() else tok for tok in re.split(r"(\d+)", name)]


def _sort_main_rows(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    return sorted(
        rows,
        key=lambda r: (
            list(WORKLOAD_LABELS.keys()).index(r["workload"]),
            0 if r["rps_label"] == "burst" else 1,
            r["rps"] if r["rps"] is not None else -1.0,
            SYSTEM_ORDER.index(r["system"]) if r["system"] in SYSTEM_ORDER else 99,
        ),
    )


def dedupe_latest(rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Keep latest run_dir per (workload, system, rps_label), preferring non-smoke over smoke."""
    latest: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
    for row in sorted(rows, key=_natural_run_dir_key):
        key = (row["workload"], row["system"], row["rps_label"])
        latest[key] = row
    return _sort_main_rows(list(latest.values()))


def merge_main_with_reference(
    measured_rows: List[Dict[str, Any]], ref_rows: List[Dict[str, Any]]
) -> List[Dict[str, Any]]:
    merged: Dict[Tuple[str, str, str], Dict[str, Any]] = {
        (r["workload"], r["system"], r["rps_label"]): r for r in ref_rows
    }
    for r in measured_rows:
        merged[(r["workload"], r["system"], r["rps_label"])] = r
    return _sort_main_rows(list(merged.values()))


def write_tables(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = [
        "workload", "system", "mode", "rps_label", "tasks_success", "tasks_total",
        "elapsed_s", "throughput_task_s", "avg_latency_s", "p90_latency_s",
        "prefix_hit_rate", "data_source", "run_dir", "source_file",
    ]
    csv_path = out_dir / "ae_main_exp_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    n_meas = sum(1 for r in rows if str(r.get("data_source", "")).startswith("measured"))
    n_ref = len(rows) - n_meas
    md_path = out_dir / "ae_main_exp_summary.md"
    lines = [
        "# ASPLOS AE Main-Experiment Results Summary",
        "",
        f"> Provenance: **{n_meas} measured** / **{n_ref} reference** rows (total {len(rows)}). "
        "Newly executed runs automatically replace matching reference rows; pass `--measured-only` to exclude reference fallback.",
        "",
        "| Workload | System | Mode | RPS | Tasks | Throughput (task/s) | Avg Lat (s) | P90 Lat (s) | Prefix Hit (%) | Source |",
        "| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        tp = f"{r['throughput_task_s']:.4f}" if r["throughput_task_s"] is not None else "-"
        avg = f"{r['avg_latency_s']:.2f}" if r["avg_latency_s"] is not None else "-"
        p90 = f"{r['p90_latency_s']:.2f}" if r["p90_latency_s"] is not None else "-"
        hit = f"{r['prefix_hit_rate'] * 100.0:.2f}%" if r["prefix_hit_rate"] is not None else "-"
        src = r.get("data_source", "measured")
        lines.append(
            f"| {WORKLOAD_LABELS.get(r['workload'], r['workload'])} | {SYSTEM_LABELS.get(r['system'], r['system'])} | "
            f"{r['mode']} | {r['rps_label']} | {r['tasks_success']}/{r['tasks_total']} | {tp} | {avg} | {p90} | {hit} | {src} |"
        )
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[AE PLOT] Wrote {csv_path} and {md_path} ({n_meas} measured, {n_ref} reference)")


# =============================================================================
# Fig. 8 & Fig. 9 — Shared Single-Axis Grouped Normalized Throughput
# =============================================================================
def _plot_shared_axis_throughput(
    rows: List[Dict[str, Any]],
    group_specs: List[Tuple[str, List[Tuple[str, str]]]],
    out_stem: Path,
    *,
    width: float = 3.55,
    height: float = 1.50,
    compact_legend: bool = False,
) -> None:
    burst_rows = [r for r in rows if r["rps_label"] == "burst" and r["throughput_task_s"]]
    # Prefer non-smoke rows when available for each workload
    by_wl: Dict[str, List[Dict[str, Any]]] = {}
    for r in burst_rows:
        by_wl.setdefault(r["workload"], []).append(r)
    for wl, wl_list in list(by_wl.items()):
        non_smoke = [r for r in wl_list if r["mode"] != "smoke"]
        by_wl[wl] = non_smoke if non_smoke else wl_list

    active_groups: List[Tuple[str, List[Tuple[str, str]]]] = []
    for title, items in group_specs:
        present = [(wl, lbl) for wl, lbl in items if wl in by_wl]
        if present:
            active_groups.append((title, present))
    if not active_groups:
        return

    all_systems = [
        a for a in SYSTEM_ORDER
        if any(r["system"] == a for _, items in active_groups for wl, _ in items for r in by_wl[wl])
    ]
    if not all_systems:
        return

    fig = plt.figure(figsize=(width, height))
    left, right = 0.46, 0.04
    axes_width = width - left - right
    ax = fig.add_axes([left / width, 0.22 / height, axes_width / width, 0.82 / height])

    positions: List[List[float]] = []
    cursor = 0.0
    for _, items in active_groups:
        positions.append([cursor + i for i in range(len(items))])
        cursor += len(items) + 0.28

    xmin = -0.55
    xmax = positions[-1][-1] + 0.62
    ax.set_xlim(xmin, xmax)

    # Determine per-slot systems and normalized values
    max_systems_in_slot = max(
        len({r["system"] for r in by_wl[wl] if r["system"] in all_systems})
        for _, items in active_groups for wl, _ in items
    )
    step = 0.82 / max(1, max_systems_in_slot)

    observed_vals: List[float] = []
    any_normalized = False
    tick_positions: List[float] = []
    tick_labels: List[str] = []

    for g_idx, (title, items) in enumerate(active_groups):
        for center, (wl, model_lbl) in zip(positions[g_idx], items):
            tick_positions.append(center)
            tick_labels.append(model_lbl)
            wl_rows = by_wl[wl]
            row_map = {r["system"]: r for r in wl_rows}
            slot_systems = [a for a in all_systems if a in row_map]
            sgl = row_map.get("sglang")
            norm = sgl["throughput_task_s"] if sgl and sgl["throughput_task_s"] > 0 else None
            if norm is not None:
                any_normalized = True
            for j, system in enumerate(slot_systems):
                val = row_map[system]["throughput_task_s"]
                plot_val = (val / norm) if norm else val
                observed_vals.append(plot_val)
                x = center + (j - (len(slot_systems) - 1) / 2.0) * step
                ax.bar(x, plot_val, width=step * 0.86, zorder=3, **bar_style(system))
                if system == "mosaic":
                    lbl_txt = f"{plot_val:.2f}×" if norm else f"{plot_val:.3g}"
                    ax.annotate(
                        lbl_txt,
                        xy=(x, plot_val),
                        xytext=(0, 2),
                        textcoords="offset points",
                        ha="center",
                        va="bottom",
                        fontsize=ANNOTATION_SIZE,
                        weight="bold",
                        color=LINE_STYLES["mosaic"]["color"],
                        zorder=5,
                    )

        heading_center = sum(positions[g_idx]) / len(positions[g_idx])
        heading_x = left + (heading_center - xmin) / (xmax - xmin) * axes_width
        fig.text(
            heading_x / width,
            1.14 / height,
            title,
            ha="center",
            va="center",
            fontsize=TITLE_SIZE,
            weight="bold",
        )
        if g_idx > 0:
            boundary = (positions[g_idx - 1][-1] + positions[g_idx][0]) / 2.0
            ax.axvline(boundary, color="#BBBBBB", linestyle=(0, (2, 2)), linewidth=0.5, zorder=1)

    if any_normalized:
        ymax = max(1.5, math.ceil(max(observed_vals) * 1.20 * 2.0) / 2.0)
        ax.set_ylim(0, ymax)
        ax.axhline(1.0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.6, zorder=2)
        ax.set_ylabel("Norm. Throughput", fontsize=LABEL_SIZE, labelpad=2.5)
    else:
        ax.set_ylim(0, max(observed_vals) * 1.25)
        ax.set_ylabel("Throughput (task/s)", fontsize=LABEL_SIZE, labelpad=2.5)

    ax.set_xticks(tick_positions, tick_labels)
    ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 2.5, 5, 10]))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    style_axes(ax, grid_axis="y", x_tick_len=0.0)
    ax.tick_params(axis="x", pad=3.0)

    use_compact = compact_legend or len(all_systems) > 5
    lbl_map = COMPACT_SYSTEM_LABELS if use_compact else SYSTEM_LABELS
    handles = [Patch(label=lbl_map[a], **bar_style(a)) for a in all_systems]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 1.34 / height),
        ncol=len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.0,
        handleheight=0.8,
        handletextpad=0.28,
        columnspacing=0.48,
        borderpad=0.0,
        borderaxespad=0.0,
    )
    save_figure(fig, out_stem)


def plot_fig8_multi_comp(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    specs = [
        ("Search-R1", [("search_r1_4090", "Q-4B"), ("search_r1", "L-70B")]),
        ("Deep Research", [("deep_research", "L-70B")]),
        ("OpenCode", [("opencode", "Q-8B+4B")]),
    ]
    _plot_shared_axis_throughput(
        rows, specs, out_dir / "ae_multi_comp_throughput", width=3.55, height=1.50, compact_legend=True
    )


def plot_fig9_single_comp(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    specs = [
        ("BFCL", [("bfcl_qwen4b", "Q-4B"), ("bfcl", "Q-32B"), ("bfcl_llama70b", "L-70B")]),
        ("SWE Agent", [("mini_swe_qwen4b", "Q-4B"), ("mini_swe", "Q-32B"), ("mini_swe_llama70b", "L-70B")]),
    ]
    _plot_shared_axis_throughput(
        rows, specs, out_dir / "ae_single_comp_throughput", width=3.55, height=1.50, compact_legend=False
    )


# =============================================================================
# Fig. 10 — Multi-Component Online Latency (Search-R1 & Deep Research, 2x3)
# =============================================================================
def plot_fig10_online_multi(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    panel_specs = [
        ("search_r1_4090", "Search-R1", "Qwen3-4B", False),
        ("search_r1", "Search-R1", "Llama3.3-70B", False),
        ("deep_research", "Deep Research", "Llama3.3-70B", True),
    ]
    online_rows = [r for r in rows if r["rps"] is not None and r["avg_latency_s"] is not None]
    active = [p for p in panel_specs if any(r["workload"] == p[0] for r in online_rows)]
    if not active:
        return

    ncols = len(active)
    width = 1.25 * ncols + 0.50
    height = 2.25
    fig = plt.figure(figsize=(width, height))

    left_margin = 0.50
    col_gap = 0.34
    right_margin = 0.08
    panel_w = (width - left_margin - right_margin - col_gap * (ncols - 1)) / ncols
    panel_h = 0.58
    bottoms = [1.14, 0.36]
    lefts = [left_margin + c * (panel_w + col_gap) for c in range(ncols)]

    used_systems = set()
    for col, (wl, grp_title, model_lbl, is_milli) in enumerate(active):
        wl_rows = [r for r in online_rows if r["workload"] == wl]
        systems = [a for a in SYSTEM_ORDER if any(r["system"] == a for r in wl_rows)]
        used_systems.update(systems)
        scale_x = 1000.0 if is_milli else 1.0

        for row_idx, (metric_key, _) in enumerate([("avg_latency_s", "Avg. Lat (s)"), ("p90_latency_s", "P90 Lat (s)")]):
            ax = fig.add_axes([lefts[col] / width, bottoms[row_idx] / height, panel_w / width, panel_h / height])
            all_xs: List[float] = []
            all_ys: List[float] = []
            for system in systems:
                pts = sorted((r for r in wl_rows if r["system"] == system), key=lambda r: r["rps"])
                xs = [r["rps"] * scale_x for r in pts]
                ys = [
                    r[metric_key] if r[metric_key] is not None else r["avg_latency_s"]
                    for r in pts
                ]
                all_xs.extend(xs)
                all_ys.extend(ys)
                ax.plot(xs, ys, label=SYSTEM_LABELS[system], **line_plot_kwargs(system))

            ymax = max(all_ys) * 1.12 if all_ys else 1.0
            ax.set_ylim(0, ymax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
            ax.yaxis.set_major_formatter(FuncFormatter(short_number))

            if all_xs:
                uniq_x = sorted(set(all_xs))
                xmin, xmax = min(uniq_x), max(uniq_x)
                pad = max((xmax - xmin) * 0.08, 0.1)
                ax.set_xlim(xmin - pad, xmax + pad)
                ax.set_xticks(uniq_x if len(uniq_x) <= 4 else [uniq_x[0], uniq_x[len(uniq_x) // 2], uniq_x[-1]])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))

            style_axes(ax, grid_axis="y", x_tick_len=2.0)
            if row_idx == 0:
                ax.tick_params(labelbottom=False)
            elif is_milli:
                ax.text(1.0, -0.34, r"$\times 10^{-3}$", transform=ax.transAxes, ha="right", va="top", fontsize=TICK_SIZE)

        cx = (lefts[col] + panel_w / 2.0) / width
        fig.text(cx, 1.80 / height, model_lbl, ha="center", va="center", fontsize=TICK_SIZE)

    # Group headers spanning matching workload columns
    col_i = 0
    while col_i < ncols:
        grp = active[col_i][1]
        col_j = col_i
        while col_j + 1 < ncols and active[col_j + 1][1] == grp:
            col_j += 1
        x0, x1 = lefts[col_i], lefts[col_j] + panel_w
        fig.text((x0 + x1) / (2.0 * width), 1.94 / height, grp, ha="center", va="center", fontsize=TITLE_SIZE, weight="bold")
        col_i = col_j + 1

    fig.text(0.11 / width, (bottoms[0] + panel_h / 2.0) / height, "Avg. Lat (s)", rotation=90, ha="center", va="center", fontsize=LABEL_SIZE)
    fig.text(0.11 / width, (bottoms[1] + panel_h / 2.0) / height, "P90 Lat (s)", rotation=90, ha="center", va="center", fontsize=LABEL_SIZE)
    fig.text((lefts[0] + lefts[-1] + panel_w) / (2.0 * width), 0.07 / height, "Request Rate (req/s)", ha="center", va="center", fontsize=LABEL_SIZE)

    ordered_systems = [a for a in SYSTEM_ORDER if a in used_systems]
    lbl_map = COMPACT_SYSTEM_LABELS if len(ordered_systems) > 5 else SYSTEM_LABELS
    handles = [Line2D([], [], label=lbl_map[a], **line_plot_kwargs(a)) for a in ordered_systems]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 2.13 / height),
        ncol=len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=0.55,
    )
    save_figure(fig, out_dir / "ae_online_latency_multi")


# =============================================================================
# Fig. 11 — OpenCode Online Latency (1x2 side-by-side)
# =============================================================================
def plot_fig11_online_opencode(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    oc_rows = [
        r for r in rows
        if r["workload"] == "opencode" and r["rps"] is not None and r["avg_latency_s"] is not None
    ]
    if not oc_rows:
        return

    systems = [a for a in SYSTEM_ORDER if any(r["system"] == a for r in oc_rows)]
    width, height = 3.50, 1.48
    fig = plt.figure(figsize=(width, height))

    lefts = [0.46, 2.10]
    panel_w, panel_h = 1.24, 0.78
    bottom = 0.34

    for col, (metric_key, ylabel) in enumerate([("avg_latency_s", "Avg. Lat (s)"), ("p90_latency_s", "P90 Lat (s)")]):
        ax = fig.add_axes([lefts[col] / width, bottom / height, panel_w / width, panel_h / height])
        all_xs: List[float] = []
        all_ys: List[float] = []
        for system in systems:
            pts = sorted((r for r in oc_rows if r["system"] == system), key=lambda r: r["rps"])
            xs = [r["rps"] * 1000.0 for r in pts]
            ys = [r[metric_key] if r[metric_key] is not None else r["avg_latency_s"] for r in pts]
            all_xs.extend(xs)
            all_ys.extend(ys)
            ax.plot(xs, ys, label=SYSTEM_LABELS[system], **line_plot_kwargs(system))

        ax.set_ylim(0, max(all_ys) * 1.12 if all_ys else 1.0)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(short_number))
        uniq_x = sorted(set(all_xs))
        if uniq_x:
            xmin, xmax = min(uniq_x), max(uniq_x)
            pad = max((xmax - xmin) * 0.08, 0.5)
            ax.set_xlim(xmin - pad, xmax + pad)
            ax.set_xticks(uniq_x if len(uniq_x) <= 4 else [uniq_x[0], uniq_x[len(uniq_x) // 2], uniq_x[-1]])
            ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        ax.set_ylabel(ylabel, fontsize=LABEL_SIZE, labelpad=2.0)
        style_axes(ax, grid_axis="y", x_tick_len=2.0)

    fig.text(0.52, 0.08 / height, r"Request Rate ($10^{-3}$ req/s)", ha="center", va="center", fontsize=LABEL_SIZE)
    lbl_map = COMPACT_SYSTEM_LABELS if len(systems) > 5 else SYSTEM_LABELS
    handles = [Line2D([], [], label=lbl_map[a], **line_plot_kwargs(a)) for a in systems]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.5, 1.32 / height),
        ncol=len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=0.55,
    )
    save_figure(fig, out_dir / "ae_online_latency_opencode")


# =============================================================================
# Fig. 12 — Single-Component Online Latency (4x3 grid: BFCL + SWE x 3 models)
# =============================================================================
def plot_fig12_online_single(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    online_rows = [
        r for r in rows
        if r["workload"] in SINGLE_COMP_WORKLOADS and r["rps"] is not None and r["avg_latency_s"] is not None
    ]
    if not online_rows:
        return

    model_cols = [
        ("Qwen3-4B", "bfcl_qwen4b", "mini_swe_qwen4b"),
        ("Qwen3-32B", "bfcl", "mini_swe"),
        ("Llama3.3-70B", "bfcl_llama70b", "mini_swe_llama70b"),
    ]
    active_cols = [
        m for m in model_cols
        if any(r["workload"] in (m[1], m[2]) for r in online_rows)
    ]
    ds_rows_spec = [
        ("BFCL", 1),
        ("SWE Agent", 2),
    ]
    active_ds = [
        (ds_lbl, idx) for ds_lbl, idx in ds_rows_spec
        if any(r["workload"] == m[idx] for m in active_cols for r in online_rows)
    ]
    if not active_cols or not active_ds:
        return

    ncols = len(active_cols)
    nrows = len(active_ds) * 2
    width = max(3.55, 1.05 * ncols + 0.65)
    height = 0.64 * nrows + 0.58
    fig = plt.figure(figsize=(width, height))

    left_margin = 0.62
    col_gap = 0.30
    right_margin = 0.08
    panel_w = (width - left_margin - right_margin - col_gap * (ncols - 1)) / ncols
    panel_h = 0.44
    lefts = [left_margin + c * (panel_w + col_gap) for c in range(ncols)]

    row_gap = 0.16
    ds_gap = 0.24
    bottoms: List[float] = []
    y_cur = 0.34
    # Build from bottom up
    for ds_i in range(len(active_ds) - 1, -1, -1):
        bottoms.insert(0, y_cur)  # P90
        y_cur += panel_h + row_gap
        bottoms.insert(0, y_cur)  # Avg
        y_cur += panel_h + (ds_gap if ds_i > 0 else 0.0)

    used_systems = set()
    for ds_i, (ds_lbl, col_field_idx) in enumerate(active_ds):
        for m_idx, (metric_key, m_lbl) in enumerate([("avg_latency_s", "Avg. Lat."), ("p90_latency_s", "P90 Lat.")]):
            row = ds_i * 2 + m_idx
            for col, (model_lbl, bfcl_wl, swe_wl) in enumerate(active_cols):
                wl = bfcl_wl if col_field_idx == 1 else swe_wl
                ax = fig.add_axes([lefts[col] / width, bottoms[row] / height, panel_w / width, panel_h / height])
                wl_rows = [r for r in online_rows if r["workload"] == wl]
                systems = [a for a in SYSTEM_ORDER if any(r["system"] == a for r in wl_rows)]
                used_systems.update(systems)
                all_xs: List[float] = []
                all_ys: List[float] = []
                for system in systems:
                    pts = sorted((r for r in wl_rows if r["system"] == system), key=lambda r: r["rps"])
                    xs = [r["rps"] for r in pts]
                    ys = [r[metric_key] if r[metric_key] is not None else r["avg_latency_s"] for r in pts]
                    all_xs.extend(xs)
                    all_ys.extend(ys)
                    ax.plot(xs, ys, label=SYSTEM_LABELS[system], **line_plot_kwargs(system))
                if all_ys:
                    ax.set_ylim(0, max(all_ys) * 1.12)
                    ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
                    ax.yaxis.set_major_formatter(FuncFormatter(short_number))
                if all_xs:
                    uniq_x = sorted(set(all_xs))
                    xmin, xmax = min(uniq_x), max(uniq_x)
                    pad = max((xmax - xmin) * 0.08, 0.005)
                    ax.set_xlim(xmin - pad, xmax + pad)
                    xticks = [0.1, 0.2, 0.3] if col_field_idx == 1 else [0.04, 0.12]
                    if xmin <= xticks[0] and xmax >= xticks[-1]:
                        ax.set_xticks(xticks)
                    else:
                        ax.set_xticks(uniq_x[:3])
                    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
                style_axes(ax, grid_axis="y", x_tick_len=2.0)

            fig.text(0.24 / width, (bottoms[row] + panel_h / 2.0) / height, m_lbl,
                     rotation=90, ha="center", va="center", fontsize=TICK_SIZE)

        ds_mid = (bottoms[ds_i * 2] + panel_h + bottoms[ds_i * 2 + 1]) / 2.0
        fig.text(0.08 / width, ds_mid / height, ds_lbl,
                 rotation=90, ha="center", va="center", fontsize=LABEL_SIZE, weight="bold")

    top_y = bottoms[0] + panel_h
    for col, (model_lbl, _, _) in enumerate(active_cols):
        fig.text((lefts[col] + panel_w / 2.0) / width, (top_y + 0.14) / height, model_lbl,
                 ha="center", va="center", fontsize=LABEL_SIZE)

    fig.text(0.54, 0.08 / height, "Request rate (req/s)", ha="center", va="center", fontsize=LABEL_SIZE)

    ordered_systems = [a for a in SYSTEM_ORDER if a in used_systems]
    handles = [Line2D([], [], label=SYSTEM_LABELS[a], **line_plot_kwargs(a)) for a in ordered_systems]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.52, (top_y + 0.32) / height),
        ncol=len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=0.55,
    )
    save_figure(fig, out_dir / "ae_online_latency_single")


# =============================================================================
# Fig. 13 — Single-Component Prefix Cache Hit Rate vs. RPS (2x3 grid)
# =============================================================================
def plot_fig13_prefix_hit_vs_rps(rows: List[Dict[str, Any]], out_dir: Path) -> None:
    hit_rows = [
        r for r in rows
        if r["workload"] in SINGLE_COMP_WORKLOADS and r["rps"] is not None and r["prefix_hit_rate"] is not None
    ]
    if not hit_rows:
        return

    model_cols = [
        ("Qwen3-4B", "bfcl_qwen4b", "mini_swe_qwen4b"),
        ("Qwen3-32B", "bfcl", "mini_swe"),
        ("Llama3.3-70B", "bfcl_llama70b", "mini_swe_llama70b"),
    ]
    active_cols = [m for m in model_cols if any(r["workload"] in (m[1], m[2]) for r in hit_rows)]
    active_ds = [
        (lbl, idx) for lbl, idx in [("BFCL", 1), ("SWE Agent", 2)]
        if any(r["workload"] == m[idx] for m in active_cols for r in hit_rows)
    ]
    if not active_cols or not active_ds:
        return

    ncols = len(active_cols)
    nrows = len(active_ds)
    width = max(3.55, 1.05 * ncols + 0.65)
    height = 0.66 * nrows + 0.56
    fig = plt.figure(figsize=(width, height))

    left_margin = 0.58
    col_gap = 0.30
    right_margin = 0.08
    panel_w = (width - left_margin - right_margin - col_gap * (ncols - 1)) / ncols
    panel_h = 0.44
    lefts = [left_margin + c * (panel_w + col_gap) for c in range(ncols)]
    bottoms = [0.32 + (nrows - 1 - r) * (panel_h + 0.22) for r in range(nrows)]

    used_systems = set()
    for r_idx, (ds_lbl, col_field_idx) in enumerate(active_ds):
        for col, (_, bfcl_wl, swe_wl) in enumerate(active_cols):
            wl = bfcl_wl if col_field_idx == 1 else swe_wl
            ax = fig.add_axes([lefts[col] / width, bottoms[r_idx] / height, panel_w / width, panel_h / height])
            wl_rows = [r for r in hit_rows if r["workload"] == wl]
            systems = [a for a in SYSTEM_ORDER if any(r["system"] == a for r in wl_rows)]
            used_systems.update(systems)
            all_xs: List[float] = []
            for system in systems:
                pts = sorted((r for r in wl_rows if r["system"] == system), key=lambda r: r["rps"])
                xs = [r["rps"] for r in pts]
                ys = [r["prefix_hit_rate"] * 100.0 for r in pts]
                all_xs.extend(xs)
                ax.plot(xs, ys, label=SYSTEM_LABELS[system], **line_plot_kwargs(system))
            ax.set_ylim(0, 105)
            ax.set_yticks([0, 50, 100])
            if all_xs:
                uniq_x = sorted(set(all_xs))
                xmin, xmax = min(uniq_x), max(uniq_x)
                pad = max((xmax - xmin) * 0.08, 0.005)
                ax.set_xlim(xmin - pad, xmax + pad)
                xticks = [0.1, 0.2, 0.3] if col_field_idx == 1 else [0.04, 0.12]
                if xmin <= xticks[0] and xmax >= xticks[-1]:
                    ax.set_xticks(xticks)
                else:
                    ax.set_xticks(uniq_x[:3])
                ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
            style_axes(ax, grid_axis="y", x_tick_len=2.0)

        fig.text(0.08 / width, (bottoms[r_idx] + panel_h / 2.0) / height, ds_lbl,
                 rotation=90, ha="center", va="center", fontsize=LABEL_SIZE, weight="bold")

    top_y = bottoms[0] + panel_h
    for col, (model_lbl, _, _) in enumerate(active_cols):
        fig.text((lefts[col] + panel_w / 2.0) / width, (top_y + 0.13) / height, model_lbl,
                 ha="center", va="center", fontsize=LABEL_SIZE)

    center_y = (bottoms[0] + panel_h + bottoms[-1]) / 2.0
    fig.text(0.24 / width, center_y / height, "Prefix Cache Hit Rate (%)",
             rotation=90, ha="center", va="center", fontsize=LABEL_SIZE)
    fig.text(0.54, 0.08 / height, "Request rate (req/s)", ha="center", va="center", fontsize=LABEL_SIZE)

    ordered_systems = [a for a in SYSTEM_ORDER if a in used_systems]
    handles = [Line2D([], [], label=SYSTEM_LABELS[a], **line_plot_kwargs(a)) for a in ordered_systems]
    fig.legend(
        handles=handles,
        loc="center",
        bbox_to_anchor=(0.52, (top_y + 0.31) / height),
        ncol=len(handles),
        frameon=False,
        fontsize=LEGEND_SIZE,
        handlelength=1.25,
        handletextpad=0.30,
        columnspacing=0.55,
    )
    save_figure(fig, out_dir / "ae_prefix_hit_rate_vs_rps")


# =============================================================================
# Fig. 14a — Shared IVF GPU Partition Hit Rate & Norm. P90 Retrieval Latency
# =============================================================================
def collect_and_plot_faiss_hit_tail(
    results_root: Path,
    out_dir: Path,
    reference_dir: Optional[Path] = None,
    include_smoke: bool = False,
) -> None:
    merged: Dict[Tuple[str, str], Dict[str, Any]] = {}
    fieldnames: List[str] = []

    if reference_dir is not None and (reference_dir / "ae_faiss_hit_tail_summary.csv").is_file():
        with (reference_dir / "ae_faiss_hit_tail_summary.csv").open("r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            fieldnames = list(reader.fieldnames or [])
            for r in reader:
                r["data_source"] = "reference"
                merged[(r.get("workload", ""), r.get("method", ""))] = r

    faiss_root = results_root / "microbench" / "faiss_hit_tail"
    if faiss_root.is_dir():
        candidates = sorted(
            p for p in faiss_root.iterdir()
            if p.is_dir()
            and (p / "figures" / "normalized_summary.csv").is_file()
            and (include_smoke or not p.name.endswith("-smoke"))
        )
        # Prefer non-smoke over smoke when both exist
        non_smoke = [p for p in candidates if not p.name.endswith("-smoke")]
        chosen = non_smoke[-1] if non_smoke else (candidates[-1] if candidates else None)
        if chosen is not None:
            src_tag = "measured (smoke)" if chosen.name.endswith("-smoke") else "measured"
            with (chosen / "figures" / "normalized_summary.csv").open("r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                if not fieldnames:
                    fieldnames = list(reader.fieldnames or [])
                for r in reader:
                    r["data_source"] = src_tag
                    merged[(r.get("workload", ""), r.get("method", ""))] = r

    if not merged:
        return

    method_rank = {"LRU": 0, "LFU": 1, "Ours": 2}
    wl_rank = {"deep_research": 0, "search_r1": 1}
    rows = [
        merged[k]
        for k in sorted(merged.keys(), key=lambda k: (wl_rank.get(k[0], 9), method_rank.get(k[1], 9)))
    ]

    out_dir.mkdir(parents=True, exist_ok=True)
    if "data_source" not in fieldnames:
        fieldnames.append("data_source")
    dst_csv = out_dir / "ae_faiss_hit_tail_summary.csv"
    with dst_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n_meas = sum(1 for r in rows if str(r.get("data_source", "")).startswith("measured"))
    n_ref = len(rows) - n_meas
    md_lines = [
        "# ASPLOS AE Shared IVF GPU Partition Hit Rate & Tail Latency (Fig. 14a)",
        "",
        f"> Provenance: **{n_meas} measured** / **{n_ref} reference** rows (total {len(rows)}).",
        "",
        "| Workload | Policy | GPU Byte Hit (%) | P90 Latency (ms) | Hit Gain vs LRU (pp) | Norm. P90 (vs LRU) | Source |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        p_ms = float(r.get("p90_ms") or r.get("p99_ms") or 0.0)
        norm_p = float(r.get("normalized_p90") or r.get("normalized_p99") or 0.0)
        hit_delta = float(r.get("hit_delta_pp") or 0.0)
        md_lines.append(
            f"| {r.get('workload', '')} | {r.get('method', '')} | "
            f"{float(r.get('byte_hit_percent', 0.0)):.2f}% | {p_ms:.2f} | "
            f"{hit_delta:+.2f} | {norm_p:.4f} | {r.get('data_source', 'measured')} |"
        )
    dst_md = out_dir / "ae_faiss_hit_tail_summary.md"
    dst_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    # Render in exact paper Fig. 14a visual style (2 stacked panels: DeepResearch, Search-R1)
    wl_order = [("deep_research", "DeepResearch"), ("search_r1", "Search-R1")]
    present_wls = [(k, lbl) for k, lbl in wl_order if any(r.get("workload") == k for r in rows)]
    if not present_wls:
        return

    method_styles = {
        "LRU":  {"color": "#4477AA", "marker": "o", "s": 28, "zorder": 3},
        "LFU":  {"color": "#228833", "marker": "^", "s": 32, "zorder": 4},
        "Ours": {"color": "#AA3377", "marker": "*", "s": 55, "zorder": 5},
    }

    width, height = 2.35, 2.15
    fig, axes = plt.subplots(len(present_wls), 1, figsize=(width, height), squeeze=False)
    for idx, (wl_key, wl_lbl) in enumerate(present_wls):
        ax = axes[idx][0]
        wl_rows = [r for r in rows if r.get("workload") == wl_key]
        xs_all: List[float] = []
        ys_all: List[float] = []
        for method in ("LRU", "LFU", "Ours"):
            m_rows = [r for r in wl_rows if r.get("method") == method]
            if not m_rows:
                continue
            xs = [float(r.get("byte_hit_percent", 0.0)) for r in m_rows]
            ys = [float(r.get("normalized_p90") or r.get("normalized_p99") or 1.0) for r in m_rows]
            xs_all.extend(xs)
            ys_all.extend(ys)
            st = method_styles[method]
            ax.scatter(
                xs, ys,
                color=st["color"], marker=st["marker"], s=st["s"],
                edgecolors="white", linewidths=0.45, label=method, zorder=st["zorder"],
            )
            if len(xs) == 1:
                if method == "LRU":
                    xytext, ha, va = (6, 2), "left", "bottom"
                elif method == "LFU":
                    xytext, ha, va = (0, -8), "center", "top"
                else:
                    xytext, ha, va = (-5, 5), "right", "bottom"
                ax.annotate(
                    f"({xs[0]:.1f}%, {ys[0]:.2f})",
                    xy=(xs[0], ys[0]),
                    xytext=xytext,
                    textcoords="offset points",
                    fontsize=5.6,
                    ha=ha,
                    va=va,
                    color=st["color"],
                )
        ax.axhline(1.0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.55, zorder=1)
        if xs_all:
            span_x = max(max(xs_all) - min(xs_all), 4.0)
            ax.set_xlim(min(xs_all) - span_x * 0.22, max(xs_all) + span_x * 0.25)
        if ys_all:
            ymin = min(0.58, min(ys_all) - 0.12)
            ax.set_ylim(ymin, max(1.16, max(ys_all) + 0.14))
        ax.set_title(wl_lbl, fontsize=TITLE_SIZE, weight="bold", pad=2.5)
        ax.set_ylabel("Norm. P90", fontsize=LABEL_SIZE, labelpad=2.0)
        if idx == len(present_wls) - 1:
            ax.set_xlabel("GPU byte hit (%)", fontsize=LABEL_SIZE, labelpad=2.0)
        style_axes(ax, grid_axis="y", x_tick_len=2.0)

    handles = [
        Line2D([], [], color="none", marker=method_styles[m]["marker"],
               markerfacecolor=method_styles[m]["color"], markeredgecolor="white",
               markeredgewidth=0.45, markersize=5.5 if m != "Ours" else 7.0, label=m)
        for m in ("LRU", "LFU", "Ours")
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.02),
        ncol=3, frameon=False, fontsize=LEGEND_SIZE, handletextpad=0.15, columnspacing=0.8,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=0.6)
    save_figure(fig, out_dir / "ae_faiss_hit_tail")
    print(f"[AE PLOT] Wrote {dst_csv} and {dst_md}")


# =============================================================================
# Fig. 14b — OpenCode Dynamic Budget Trajectory (from live GMM telemetry)
# =============================================================================
def _load_opencode_telemetry(path: Path) -> Optional[Dict[str, np.ndarray]]:
    t_min: List[float] = []
    main_inf: List[float] = []
    sub_inf: List[float] = []
    main_share: List[float] = []
    sub_share: List[float] = []
    t0: Optional[int] = None

    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            mono = rec.get("monotonic_ns")
            comps = rec.get("components") or {}
            parent = (comps.get("parent") or {}).get("state") or {}
            child = (comps.get("child") or {}).get("state") or {}
            pb = (parent.get("budget") or {}).get("actual_bytes")
            cb = (child.get("budget") or {}).get("actual_bytes")
            pq = parent.get("queue") or {}
            cq = child.get("queue") or {}
            if mono is None or pb is None or cb is None:
                continue
            tot = float(pb) + float(cb)
            if tot <= 0:
                continue
            if t0 is None:
                t0 = int(mono)
            t_min.append((int(mono) - t0) / 60e9)
            main_inf.append(float(pq.get("running_count", 0)) + float(pq.get("pending_count", 0)))
            sub_inf.append(float(cq.get("running_count", 0)) + float(cq.get("pending_count", 0)))
            main_share.append(float(pb) / tot * 100.0)
            sub_share.append(float(cb) / tot * 100.0)

    if len(t_min) < 20:
        return None
    return {
        "t_min": np.asarray(t_min, dtype=float),
        "main_inf": np.asarray(main_inf, dtype=float),
        "sub_inf": np.asarray(sub_inf, dtype=float),
        "main_share": np.asarray(main_share, dtype=float),
        "sub_share": np.asarray(sub_share, dtype=float),
    }


def _load_reference_budget_dynamics(csv_path: Path) -> Optional[Dict[str, np.ndarray]]:
    if not csv_path.is_file():
        return None
    t_min: List[float] = []
    main_inf: List[float] = []
    sub_inf: List[float] = []
    main_share: List[float] = []
    sub_share: List[float] = []
    with csv_path.open("r", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            t_min.append(float(r["t_min"]))
            main_inf.append(float(r["main_inf"]))
            sub_inf.append(float(r["sub_inf"]))
            main_share.append(float(r["main_share"]))
            sub_share.append(float(r["sub_share"]))
    if len(t_min) < 20:
        return None
    return {
        "t_min": np.asarray(t_min, dtype=float),
        "main_inf": np.asarray(main_inf, dtype=float),
        "sub_inf": np.asarray(sub_inf, dtype=float),
        "main_share": np.asarray(main_share, dtype=float),
        "sub_share": np.asarray(sub_share, dtype=float),
    }


def collect_and_plot_budget_dynamics(
    results_root: Path,
    out_dir: Path,
    include_smoke: bool,
    reference_dir: Optional[Path] = None,
) -> None:
    oc_dir = results_root / "main_exp" / "opencode"
    data: Optional[Dict[str, np.ndarray]] = None
    best_source_lbl = ""

    if oc_dir.is_dir():
        candidates: List[Tuple[int, float, List[Any], Path]] = []
        for p in sorted(oc_dir.glob("*/*/runtime/multi-engine-telemetry.jsonl")):
            run_name = p.parent.parent.parent.name
            rps_dir_name = p.parent.parent.name
            system, mode = _parse_run_dir_meta(run_name)
            if system != "mosaic":
                continue
            if not include_smoke and mode == "smoke":
                continue
            # Fig. 14b depicts an online OpenCode scenario; keep the online reference
            # trace when only offline burst runs exist (unless --measured-only / smoke).
            if reference_dir is not None and not include_smoke and mode != "online":
                continue
            d = _load_opencode_telemetry(p)
            if d is None:
                continue
            m_rps = re.match(r"rps-([0-9.]+)", rps_dir_name)
            rps_val = float(m_rps.group(1)) if m_rps else 0.0
            prio = 2 if mode == "online" else (1 if mode == "burst" else 0)
            nat_key = [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", f"{run_name}/{rps_dir_name}")]
            candidates.append((prio, rps_val, nat_key, p))
        if candidates:
            candidates.sort(key=lambda x: (x[0], x[1], x[2]))
            best_path = candidates[-1][3]
            data = _load_opencode_telemetry(best_path)
            best_source_lbl = f"{best_path} (measured)"

    if data is None and reference_dir is not None:
        ref_csv = reference_dir / "ae_budget_dynamics_reference.csv"
        data = _load_reference_budget_dynamics(ref_csv)
        if data is not None:
            best_source_lbl = f"{ref_csv} (reference)"

    if data is None:
        return

    # Smooth in-flight requests slightly with 20s rolling window for crisp visual readability
    t = data["t_min"]
    win = max(1, min(15, len(t) // 120))
    kernel = np.ones(win) / win
    main_inf_s = np.convolve(data["main_inf"], kernel, mode="same")
    sub_inf_s = np.convolve(data["sub_inf"], kernel, mode="same")

    c_main = "#4477AA"
    c_sub = "#CC6633"

    width, height = 2.45, 2.15
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(width, height), sharex=True)

    ax1.plot(t, main_inf_s, color=c_main, linewidth=1.1, label="Main")
    ax1.plot(t, sub_inf_s, color=c_sub, linewidth=1.1, label="Subagent")
    ax1.set_title("In-flight Req.", fontsize=TITLE_SIZE, pad=2.0)
    ax1.set_ylim(0, max(float(main_inf_s.max()), float(sub_inf_s.max())) * 1.15 + 1.0)
    ax1.yaxis.set_major_locator(MaxNLocator(nbins=3, integer=True))
    style_axes(ax1, grid_axis="y", x_tick_len=2.0)
    ax1.tick_params(labelbottom=False)

    ax2.plot(t, data["main_share"], color=c_main, linewidth=1.2)
    ax2.fill_between(t, 0, data["main_share"], color=c_main, alpha=0.14)
    ax2.plot(t, data["sub_share"], color=c_sub, linewidth=1.2)
    ax2.fill_between(t, 0, data["sub_share"], color=c_sub, alpha=0.10)
    ax2.set_title("Budget share (%)", fontsize=TITLE_SIZE, pad=2.0)
    ax2.set_ylim(0, 100)
    ax2.set_yticks([0, 50, 100])
    ax2.set_xlabel("Time (min)", fontsize=LABEL_SIZE, labelpad=2.0)
    ax2.set_xlim(0, max(float(t[-1]), 1.0))
    ax2.xaxis.set_major_locator(MaxNLocator(nbins=4, integer=True))
    style_axes(ax2, grid_axis="y", x_tick_len=2.0)

    handles = [
        Line2D([], [], color=c_main, linewidth=1.3, label="Main"),
        Line2D([], [], color=c_sub, linewidth=1.3, label="Subagent"),
    ]
    fig.legend(
        handles=handles, loc="upper center", bbox_to_anchor=(0.54, 1.02),
        ncol=2, frameon=False, fontsize=LEGEND_SIZE, handlelength=1.4, columnspacing=1.0,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93], h_pad=0.55)
    out_dir.mkdir(parents=True, exist_ok=True)
    save_figure(fig, out_dir / "ae_budget_dynamics")
    print(f"[AE PLOT] Fig. 14b source telemetry: {best_source_lbl}")


# =============================================================================
# Fig. 14c — Initial Budget Sensitivity (Search-R1 + OpenCode, ±5% band)
# =============================================================================
def collect_and_plot_sensitivity(
    results_root: Path,
    main_rows: List[Dict[str, Any]],
    out_dir: Path,
    include_smoke: bool,
    reference_dir: Optional[Path] = None,
) -> None:
    ratio_names = {(5.0, 40.0): "1:8", (15.0, 30.0): "1:2", (22.5, 22.5): "1:1", (30.0, 15.0): "2:1", (40.0, 5.0): "8:1"}
    latest_sr1: Dict[Tuple[int, str], Dict[str, Any]] = {}
    latest_oc: Dict[Tuple[float, float], Dict[str, Any]] = {}

    if reference_dir is not None and (reference_dir / "ae_sensitivity_summary.csv").is_file():
        with (reference_dir / "ae_sensitivity_summary.csv").open("r", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                wl = raw.get("workload", "")
                setting = raw.get("setting", "")
                tp = _opt_float(raw.get("throughput_task_s"))
                if not tp:
                    continue
                if wl == "search_r1":
                    m = re.match(r"IVF=(\d+)%_Emb=(CPU|GPU)", setting)
                    if m:
                        pct, emb = int(m.group(1)), m.group(2).lower()
                        latest_sr1[(pct, emb)] = {
                            "workload": "search_r1",
                            "ivf_pct": pct,
                            "emb_mode": emb,
                            "throughput_task_s": tp,
                            "run_dir": raw.get("run_dir", "reference"),
                            "data_source": "reference",
                        }
                elif wl == "opencode":
                    m = re.search(r"\(([0-9.]+):([0-9.]+)\s*GiB\)", setting)
                    if m:
                        pg, cg = float(m.group(1)), float(m.group(2))
                        latest_oc[(pg, cg)] = {
                            "workload": "opencode",
                            "parent_gib": pg,
                            "child_gib": cg,
                            "ratio_label": ratio_names.get((pg, cg), f"{pg:g}:{cg:g}"),
                            "throughput_task_s": tp,
                            "run_dir": raw.get("run_dir", "reference"),
                            "data_source": "reference",
                        }

    # Re-use 1:1 from main_exp if available (measured main_exp overrides reference 1:1)
    for mr in main_rows:
        if mr["workload"] == "opencode" and mr["system"] == "mosaic" and mr["rps_label"] == "burst" and mr.get("throughput_task_s"):
            src = mr.get("data_source", "measured")
            if (22.5, 22.5) not in latest_oc or str(src).startswith("measured"):
                latest_oc[(22.5, 22.5)] = dict(
                    mr, parent_gib=22.5, child_gib=22.5, ratio_label="1:1", data_source=src
                )

    sens_root = results_root / "microbench" / "sensitivity"
    if sens_root.is_dir():
        sr1_dir = sens_root / "search_r1"
        if sr1_dir.is_dir():
            for run_dir in sorted(
                (p for p in sr1_dir.iterdir() if p.is_dir()),
                key=lambda d: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", d.name)],
            ):
                m = re.search(r"-(1|20|45|90)_(gpu|cpu)-(smoke|burst)$", run_dir.name)
                if not m:
                    continue
                pct, emb, mode = int(m.group(1)), m.group(2), m.group(3)
                if not include_smoke and mode == "smoke":
                    continue
                src_tag = "measured (smoke)" if mode == "smoke" else "measured"
                for pr in _parse_retrieval_summary("search_r1", run_dir, f"{pct}_{emb}", mode):
                    if pr.get("throughput_task_s"):
                        prev = latest_sr1.get((pct, emb))
                        if prev and prev.get("data_source") == "measured" and mode == "smoke":
                            continue
                        latest_sr1[(pct, emb)] = dict(pr, ivf_pct=pct, emb_mode=emb, data_source=src_tag)

        oc_dir = sens_root / "opencode"
        if oc_dir.is_dir():
            for run_dir in sorted(
                (p for p in oc_dir.iterdir() if p.is_dir()),
                key=lambda d: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", d.name)],
            ):
                m = re.search(r"-p([0-9p]+)-c([0-9p]+)-(smoke|burst)$", run_dir.name)
                if not m:
                    continue
                pg = float(m.group(1).replace("p", "."))
                cg = float(m.group(2).replace("p", "."))
                mode = m.group(3)
                if not include_smoke and mode == "smoke":
                    continue
                src_tag = "measured (smoke)" if mode == "smoke" else "measured"
                for pr in _parse_opencode_run(run_dir, f"{pg:g}:{cg:g}", mode):
                    if pr.get("throughput_task_s"):
                        prev = latest_oc.get((pg, cg))
                        if prev and prev.get("data_source") == "measured" and mode == "smoke":
                            continue
                        latest_oc[(pg, cg)] = dict(
                            pr,
                            parent_gib=pg,
                            child_gib=cg,
                            ratio_label=ratio_names.get((pg, cg), f"{pg:g}:{cg:g}"),
                            data_source=src_tag,
                        )

    sr1_rows = list(latest_sr1.values())
    oc_rows = list(latest_oc.values())
    if not sr1_rows and len(oc_rows) <= 1:
        return

    c_mosaic = LINE_STYLES["mosaic"]["color"]
    width, height = 2.65, 2.25
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(width, height))

    sr1_ref = next(
        (r["throughput_task_s"] for r in main_rows if r["workload"] == "search_r1" and r["system"] == "mosaic" and r["rps_label"] == "burst"),
        None,
    )
    if sr1_rows:
        latest_sr1: Dict[Tuple[int, str], Dict[str, Any]] = {}
        for r in sr1_rows:
            latest_sr1[(r["ivf_pct"], r["emb_mode"])] = r
        ref = sr1_ref or next(iter(latest_sr1.values()))["throughput_task_s"]
        for emb_mode, mfc, ls, lbl in [
            ("gpu", c_mosaic, "-", "Emb: GPU"),
            ("cpu", "white", "--", "Emb: CPU"),
        ]:
            pts = sorted((v for (_, e), v in latest_sr1.items() if e == emb_mode), key=lambda x: x["ivf_pct"])
            if not pts:
                continue
            ax1.plot(
                [p["ivf_pct"] for p in pts],
                [p["throughput_task_s"] / ref for p in pts],
                marker="o", markersize=3.8, linewidth=1.1, linestyle=ls,
                color=c_mosaic, markerfacecolor=mfc, markeredgewidth=0.8, label=lbl, zorder=4,
            )
        ax1.set_xticks([1, 20, 45, 90])
    ax1.axhspan(0.95, 1.05, color="#E9E9E9", zorder=0)
    ax1.axhline(1.0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.55, zorder=1)
    ax1.text(0.98, 0.72, "±5%", transform=ax1.transAxes, ha="right", va="center", fontsize=6.0, color="#666666")
    ax1.set_ylim(0.88, 1.13)
    ax1.set_yticks([0.90, 1.00, 1.10])
    ax1.set_title("Search-R1", fontsize=TITLE_SIZE, weight="bold", pad=2.0)
    ax1.set_xlabel("Initial IVF on GPU (%)", fontsize=TICK_SIZE, labelpad=1.5)
    ax1.legend(fontsize=6.0, ncol=2, frameon=False,
               loc="upper center", bbox_to_anchor=(0.5, 1.03), handlelength=1.2, columnspacing=0.8)
    style_axes(ax1, grid_axis="y", x_tick_len=2.0)

    if oc_rows:
        oc_rows.sort(key=lambda r: r["parent_gib"] / (r["parent_gib"] + r["child_gib"]))
        oc_ref = next((r["throughput_task_s"] for r in oc_rows if r["ratio_label"] == "1:1"), oc_rows[0]["throughput_task_s"])
        xs = list(range(len(oc_rows)))
        ys = [r["throughput_task_s"] / oc_ref for r in oc_rows]
        ax2.plot(xs, ys, marker="D", markersize=3.6, linewidth=1.2, color=c_mosaic,
                 markeredgecolor="white", markeredgewidth=0.45, zorder=4)
        ax2.set_xticks(xs)
        ax2.set_xticklabels([r["ratio_label"] for r in oc_rows])
        ax2.set_xlim(-0.4, max(len(xs) - 0.6, 0.6))
    ax2.axhspan(0.95, 1.05, color="#E9E9E9", zorder=0)
    ax2.axhline(1.0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.55, zorder=1)
    ax2.set_ylim(0.88, 1.12)
    ax2.set_yticks([0.90, 1.00, 1.10])
    ax2.set_title("OpenCode", fontsize=TITLE_SIZE, weight="bold", pad=2.0)
    ax2.set_xlabel("Initial budget ratio (Main : Subagent)", fontsize=TICK_SIZE, labelpad=1.5)
    style_axes(ax2, grid_axis="y", x_tick_len=2.0)

    fig.text(0.02, 0.52, "Norm. Throughput", rotation=90, ha="center", va="center", fontsize=LABEL_SIZE)
    fig.tight_layout(rect=[0.05, 0, 1, 1], h_pad=0.65)
    save_figure(fig, out_dir / "ae_sensitivity")

    # Summary CSV + Markdown
    out_dir.mkdir(parents=True, exist_ok=True)
    sens_csv = out_dir / "ae_sensitivity_summary.csv"
    sens_md = out_dir / "ae_sensitivity_summary.md"
    sens_records: List[Dict[str, Any]] = []
    if sr1_rows:
        latest_sr1_out: Dict[Tuple[int, str], Dict[str, Any]] = {}
        for r in sr1_rows:
            latest_sr1_out[(r["ivf_pct"], r["emb_mode"])] = r
        ref = sr1_ref or next(iter(latest_sr1_out.values()))["throughput_task_s"]
        for (pct, emb), r in sorted(latest_sr1_out.items(), key=lambda kv: (kv[0][1], kv[0][0])):
            sens_records.append({
                "workload": "search_r1",
                "setting": f"IVF={pct}%_Emb={emb.upper()}",
                "throughput_task_s": r["throughput_task_s"],
                "norm_throughput": r["throughput_task_s"] / ref if ref else None,
                "data_source": r.get("data_source", "measured"),
                "run_dir": r["run_dir"],
            })
    if len(oc_rows) > 1:
        oc_ref_out = next((r["throughput_task_s"] for r in oc_rows if r["ratio_label"] == "1:1"), oc_rows[0]["throughput_task_s"])
        for r in oc_rows:
            sens_records.append({
                "workload": "opencode",
                "setting": f"{r['ratio_label']} ({r['parent_gib']:g}:{r['child_gib']:g} GiB)",
                "throughput_task_s": r["throughput_task_s"],
                "norm_throughput": r["throughput_task_s"] / oc_ref_out if oc_ref_out else None,
                "data_source": r.get("data_source", "measured"),
                "run_dir": r["run_dir"],
            })
    with sens_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["workload", "setting", "throughput_task_s", "norm_throughput", "data_source", "run_dir"],
        )
        writer.writeheader()
        writer.writerows(sens_records)
    n_meas = sum(1 for r in sens_records if str(r.get("data_source", "")).startswith("measured"))
    n_ref = len(sens_records) - n_meas
    md_lines = [
        "# ASPLOS AE Initial Budget Sensitivity Summary (Fig. 14c)",
        "",
        f"> Provenance: **{n_meas} measured** / **{n_ref} reference** rows (total {len(sens_records)}).",
        "",
        "| Workload | Initial Partition | Throughput (task/s) | Normalized | Source | Run Dir |",
        "| :--- | :--- | ---: | ---: | :--- | :--- |",
    ]
    for rec in sens_records:
        md_lines.append(
            f"| {WORKLOAD_LABELS.get(rec['workload'], rec['workload'])} | {rec['setting']} | "
            f"{rec['throughput_task_s']:.4f} | {rec['norm_throughput']:.4f} | {rec['data_source']} | `{rec['run_dir']}` |"
        )
    sens_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"[AE PLOT] Wrote {sens_csv} and {sens_md} ({n_meas} measured, {n_ref} reference)")


# =============================================================================
# Fig. 15 — Multi-Component Ablation Study (naive, +L, +LA, +G, +GA, +LG, Full)
# =============================================================================
def collect_and_plot_ablation(
    results_root: Path,
    main_rows: List[Dict[str, Any]],
    out_dir: Path,
    include_smoke: bool,
    reference_dir: Optional[Path] = None,
) -> None:
    ref_by_wl_var: Dict[Tuple[str, str], Dict[str, Any]] = {}
    if reference_dir is not None and (reference_dir / "ae_ablation_summary.csv").is_file():
        with (reference_dir / "ae_ablation_summary.csv").open("r", encoding="utf-8") as f:
            for raw in csv.DictReader(f):
                wl = raw.get("workload", "")
                var = raw.get("variant", "")
                ref_by_wl_var[(wl, var)] = {
                    "workload": wl,
                    "variant": var,
                    "tasks_success": int(float(raw.get("tasks_success") or 0)),
                    "tasks_total": int(float(raw.get("tasks_total") or 0)),
                    "throughput_task_s": _opt_float(raw.get("throughput_task_s")),
                    "prefix_hit_rate": _opt_float(raw.get("prefix_hit_rate")),
                    "run_dir": raw.get("run_dir", "reference"),
                    "data_source": "reference",
                }

    abl_root = results_root / "ablation"
    abl_rows: List[Dict[str, Any]] = []
    for wl in ("search_r1", "deep_research", "opencode"):
        by_variant: Dict[str, Dict[str, Any]] = {
            v: dict(ref_by_wl_var[(wl, v)])
            for v in ABLATION_ORDER
            if (wl, v) in ref_by_wl_var
        }
        for mr in main_rows:
            if mr["workload"] == wl and mr["rps_label"] == "burst":
                src = mr.get("data_source", "measured")
                if mr["system"] == "sglang" and ("naive" not in by_variant or str(src).startswith("measured")):
                    by_variant["naive"] = dict(mr, variant="naive", data_source=src)
                elif mr["system"] == "mosaic" and ("full" not in by_variant or str(src).startswith("measured")):
                    by_variant["full"] = dict(mr, variant="full", data_source=src)
        wl_dir = abl_root / wl
        if wl_dir.is_dir():
            for run_dir in sorted(
                (p for p in wl_dir.iterdir() if p.is_dir()),
                key=lambda d: [int(t) if t.isdigit() else t for t in re.split(r"(\d+)", d.name)],
            ):
                m = re.search(r"-(naive|l|la|g|ga|lg|full)-(smoke|burst)$", run_dir.name)
                if not m:
                    continue
                variant, mode = m.group(1), m.group(2)
                if not include_smoke and mode == "smoke":
                    continue
                src_tag = "measured (smoke)" if mode == "smoke" else "measured"
                parsed = (
                    _parse_opencode_run(run_dir, variant, mode)
                    if wl == "opencode"
                    else _parse_retrieval_summary(wl, run_dir, variant, mode)
                )
                for pr in parsed:
                    if int(pr.get("tasks_success") or 0) > 0:
                        prev = by_variant.get(variant)
                        if prev and prev.get("data_source") == "measured" and mode == "smoke":
                            continue
                        by_variant[variant] = dict(pr, variant=variant, data_source=src_tag)
        if any(v in by_variant for v in ("l", "la", "g", "ga", "lg")):
            for v in ABLATION_ORDER:
                if v in by_variant:
                    abl_rows.append(by_variant[v])

    if not abl_rows:
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    csv_path = out_dir / "ae_ablation_summary.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=[
                "workload", "variant", "tasks_success", "tasks_total",
                "throughput_task_s", "prefix_hit_rate", "data_source", "run_dir",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(abl_rows)

    n_meas = sum(1 for r in abl_rows if str(r.get("data_source", "")).startswith("measured"))
    n_ref = len(abl_rows) - n_meas
    md_path = out_dir / "ae_ablation_summary.md"
    md_lines = [
        "# ASPLOS AE Ablation Summary (Fig. 15)",
        "",
        f"> Provenance: **{n_meas} measured** / **{n_ref} reference** rows (total {len(abl_rows)}).",
        "",
        "| Workload | Bar | Tasks | Throughput (task/s) | Norm. vs naive | Prefix Hit (%) | Source |",
        "| :--- | :--- | ---: | ---: | ---: | ---: | :--- |",
    ]
    for wl in ("search_r1", "deep_research", "opencode"):
        wl_rows = [r for r in abl_rows if r["workload"] == wl]
        base_tp = next((r["throughput_task_s"] for r in wl_rows if r["variant"] == "naive" and r.get("throughput_task_s")), None)
        for r in wl_rows:
            tp = r.get("throughput_task_s")
            tp_s = f"{tp:.4f}" if tp is not None else "-"
            norm_s = f"{tp / base_tp:.2f}x" if (tp is not None and base_tp) else "-"
            hit_s = f"{r['prefix_hit_rate'] * 100.0:.2f}%" if r.get("prefix_hit_rate") is not None else "-"
            md_lines.append(
                f"| {WORKLOAD_LABELS.get(wl, wl)} | {ABLATION_LABELS[r['variant']]} | "
                f"{r['tasks_success']}/{r['tasks_total']} | {tp_s} | {norm_s} | {hit_s} | {r.get('data_source', 'measured')} |"
            )
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")

    short_titles = {"search_r1": "Search-R1", "deep_research": "Deep Research", "opencode": "Open Code"}
    present_wls = [w for w in ("search_r1", "deep_research", "opencode") if any(r["workload"] == w for r in abl_rows)]

    # Paper Fig. 15 palette: pale blue/hatched intermediate bars, solid Mosaic pink for Full
    abl_styles = {
        "naive": {"facecolor": "#E0E0E0", "hatch": "", "edgecolor": "#333333", "linewidth": 0.45},
        "l":     {"facecolor": bar_fill_color("sglang", 0.55), "hatch": "//", "edgecolor": "#333333", "linewidth": 0.45},
        "la":    {"facecolor": bar_fill_color("sglang", 0.35), "hatch": "",   "edgecolor": "#333333", "linewidth": 0.45},
        "g":     {"facecolor": bar_fill_color("continuum", 0.55), "hatch": "//", "edgecolor": "#333333", "linewidth": 0.45},
        "ga":    {"facecolor": bar_fill_color("continuum", 0.35), "hatch": "",   "edgecolor": "#333333", "linewidth": 0.45},
        "lg":    {"facecolor": bar_fill_color("prism", 0.45), "hatch": "\\\\", "edgecolor": "#333333", "linewidth": 0.45},
        "full":  {"facecolor": LINE_STYLES["mosaic"]["color"], "hatch": "", "edgecolor": "#333333", "linewidth": 0.45},
    }

    width = max(SINGLE_COL_WIDTH + 0.35, 1.32 * len(present_wls))
    height = 1.48
    fig, axes = plt.subplots(1, len(present_wls), figsize=(width, height), squeeze=False)
    for idx, (ax, wl) in enumerate(zip(axes[0], present_wls)):
        wl_rows = [r for r in abl_rows if r["workload"] == wl and r.get("throughput_task_s")]
        by_v = {r["variant"]: r["throughput_task_s"] for r in wl_rows}
        base = by_v.get("naive")
        vals = [(by_v[v] / base if base else by_v[v]) if v in by_v else None for v in ABLATION_ORDER]
        valid_vals = [v for v in vals if v is not None]
        if not valid_vals:
            continue

        ymin = 0.8 if base and min(valid_vals) >= 0.85 else 0.0
        ymax = max(valid_vals) * 1.15 if base else max(valid_vals) * 1.2
        for x_pos, (v, val) in enumerate(zip(ABLATION_ORDER, vals)):
            if val is None:
                continue
            ax.bar(x_pos, val, width=0.72, zorder=3, **abl_styles[v])
            if v == "full" and base:
                if (val - ymin) / max(ymax - ymin, 1e-6) >= 0.48:
                    ax.text(
                        x_pos, ymin + (val - ymin) * 0.50, f"{val:.2f}×",
                        rotation=90, ha="center", va="center",
                        fontsize=ANNOTATION_SIZE, weight="bold", color="white", zorder=5,
                    )
                else:
                    ax.annotate(
                        f"{val:.2f}×", xy=(x_pos, val), xytext=(0, 2),
                        textcoords="offset points", ha="center", va="bottom",
                        fontsize=ANNOTATION_SIZE, weight="bold",
                        color=LINE_STYLES["mosaic"]["color"], zorder=5,
                    )

        ax.set_xticks(range(len(ABLATION_ORDER)))
        xlabels = [ABLATION_LABELS[v] for v in ABLATION_ORDER]
        ax.set_xticklabels(xlabels, rotation=58, ha="right", fontsize=TICK_SIZE - 0.3)
        # Bold "Full" tick label just like paper Fig. 15
        tick_objs = ax.get_xticklabels()
        if tick_objs:
            tick_objs[-1].set_fontweight("bold")
        ax.set_ylim(ymin, ymax)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=3, steps=[1, 2, 2.5, 5, 10]))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
        if base:
            ax.axhline(1.0, color="#777777", linestyle=(0, (3, 2)), linewidth=0.55, zorder=2)
        ax.set_title(short_titles.get(wl, wl), fontsize=TITLE_SIZE, weight="bold", pad=3.0)
        if idx == 0:
            ax.set_ylabel("Norm.\nThroughput" if base else "Throughput\n(task/s)", fontsize=LABEL_SIZE, labelpad=2.0)
        style_axes(ax, grid_axis="y", x_tick_len=0.0)

    fig.tight_layout(w_pad=0.65)
    save_figure(fig, out_dir / "ae_ablation")
    print(f"[AE PLOT] Wrote {csv_path} and {md_path}")


def main() -> int:
    ap = argparse.ArgumentParser(description="Collect AE results and generate paper-styled tables & plots.")
    ap.add_argument("--results-root", type=Path, default=Path(os.environ.get("AE_RESULTS_ROOT", "results/ae")))
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument(
        "--reference-dir",
        type=Path,
        default=SCRIPT_DIR / "reference_results",
        help="Directory with pre-recorded reference CSVs overlaid by newly measured runs.",
    )
    ap.add_argument(
        "--measured-only",
        action="store_true",
        help="Disable reference fallback and tabulate/plot only newly measured runs under --results-root.",
    )
    ap.add_argument("--include-smoke", action="store_true", help="Include smoke runs in tables and plots.")
    args = ap.parse_args()

    configure_paper_style()
    out_dir = args.out_dir or (args.results_root / "plots")
    ref_dir: Optional[Path] = None if args.measured_only else args.reference_dir
    if args.measured_only and out_dir.is_dir():
        for stale in out_dir.glob("ae_*"):
            if stale.is_file() and stale.suffix in {".pdf", ".png", ".csv", ".md"}:
                stale.unlink()

    raw_rows = collect_all(args.results_root, include_smoke=args.include_smoke)
    raw_rows = [r for r in raw_rows if int(r.get("tasks_success") or 0) > 0]
    measured_rows = dedupe_latest(raw_rows)
    ref_rows = load_reference_main_rows(ref_dir)
    rows = merge_main_with_reference(measured_rows, ref_rows)
    write_tables(rows, out_dir)
    if rows:
        plot_fig8_multi_comp(rows, out_dir)
        plot_fig9_single_comp(rows, out_dir)
        plot_fig10_online_multi(rows, out_dir)
        plot_fig11_online_opencode(rows, out_dir)
        plot_fig12_online_single(rows, out_dir)
        plot_fig13_prefix_hit_vs_rps(rows, out_dir)

    collect_and_plot_faiss_hit_tail(args.results_root, out_dir, reference_dir=ref_dir, include_smoke=args.include_smoke)
    collect_and_plot_budget_dynamics(args.results_root, out_dir, args.include_smoke, reference_dir=ref_dir)
    collect_and_plot_sensitivity(args.results_root, rows, out_dir, args.include_smoke, reference_dir=ref_dir)
    collect_and_plot_ablation(args.results_root, rows, out_dir, args.include_smoke, reference_dir=ref_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
