"""
SGLang per-request step curves: prefill tokens, cache hit rate, and timing vs step.

Each "step" is one LLM call. Data comes from `SglangModel.call_metrics` (usage + local
timing) merged with `DefaultAgent.step_timings` so wall-clock prefill/decode match
`*.timings.json`.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from minisweagent.utils.log import logger


def merge_step_timings_into_call_metrics(
    call_metrics: list[dict[str, Any]],
    step_timings: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """
    Merge agent `step_timings` query fields into per-call metrics (by step index).

    Step timings override `prefill_time_sec` / `decode_s` when present so plots align
    with persisted timings.
    """
    n = max(len(call_metrics), len(step_timings))
    out: list[dict[str, Any]] = []
    for i in range(n):
        row = dict(call_metrics[i]) if i < len(call_metrics) else {}
        if i < len(step_timings):
            q = step_timings[i].get("query") or {}
            if "prefill_s" in q:
                row["prefill_time_sec"] = q["prefill_s"]
            if "decode_s" in q:
                row["decode_s"] = q["decode_s"]
            if "server_wait_s" in q:
                row["wait_s"] = q["server_wait_s"]
            elif "wait_s" in q:
                row["wait_s"] = q["wait_s"]
            if "total_s" in q:
                row["total_s"] = q["total_s"]
        out.append(row)
    return out


def step_timings_to_call_metrics(step_timings: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Build call-metric dicts from `step_timings` only (no model usage)."""
    return merge_step_timings_into_call_metrics([], step_timings)


def get_step_curves(call_metrics: list[dict[str, Any]]) -> dict[str, Any]:
    """
    From per-call metrics (one entry per agent step / LLM call), compute step-indexed curves.

    Args:
        call_metrics: Per-call dicts with optional `prefill_tokens`, `cached_tokens`,
            `prefill_time_sec`, `decode_s`.

    Returns:
        steps, prefill_tokens, cache_hit_rates, cached_tokens, prefill_time_secs, decode_secs
    """
    if not call_metrics:
        return {
            "steps": [],
            "prefill_tokens": [],
            "cache_hit_rates": None,
            "cached_tokens": None,
            "prefill_time_secs": [],
            "decode_secs": [],
        }

    steps = list(range(1, len(call_metrics) + 1))
    prefill_tokens: list[int | None] = []
    cache_hit_rates: list[float | None] = []
    cached_tokens_list: list[int | None] = []
    prefill_time_secs: list[float | None] = []
    decode_secs: list[float | None] = []

    has_any_cached = False
    for m in call_metrics:
        prefill = m.get("prefill_tokens")
        prefill_tokens.append(prefill)
        cached = m.get("cached_tokens")
        cached_tokens_list.append(cached)
        if cached is not None:
            has_any_cached = True
        if prefill is not None and prefill > 0 and cached is not None:
            cache_hit_rates.append(round(cached / prefill, 4))
        else:
            cache_hit_rates.append(None)

        pt = m.get("prefill_time_sec")
        prefill_time_secs.append(float(pt) if pt is not None else None)
        ds = m.get("decode_s")
        decode_secs.append(float(ds) if ds is not None else None)

    return {
        "steps": steps,
        "prefill_tokens": prefill_tokens,
        "cache_hit_rates": cache_hit_rates if has_any_cached else None,
        "cached_tokens": cached_tokens_list if has_any_cached else None,
        "prefill_time_secs": prefill_time_secs,
        "decode_secs": decode_secs,
    }


def plot_step_curves(
    curves: dict[str, Any],
    *,
    instance_id: str | None = None,
    save_path: str | Path | None = None,
    title_prefix: str = "",
) -> None:
    """
    Plot prefix cache hit rate vs step and prefill token num vs step (two subplots).

    Requires matplotlib. If save_path is set, figure is saved and not shown.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping plot_step_curves")
        return

    steps = curves["steps"]
    prefill_tokens = curves["prefill_tokens"]
    cache_hit_rates = curves.get("cache_hit_rates")

    fig, axes = plt.subplots(2, 1, sharex=True, figsize=(8, 6))
    prefix = title_prefix or (f"{instance_id} — " if instance_id else "")

    ax2 = axes[1]
    # Prefill tokens vs step
    ax1 = axes[0]
    valid_prefill = [(s, p) for s, p in zip(steps, prefill_tokens) if p is not None]
    if valid_prefill:
        xs, ys = zip(*valid_prefill)
        ax1.step(xs, ys, where="mid", color="steelblue", linewidth=1.5)
        ax1.fill_between(xs, ys, alpha=0.2, step="mid")
    ax1.set_ylabel("Prefill tokens")
    ax1.set_title(f"{prefix}Prefill tokens vs step")
    ax1.grid(True, alpha=0.3)

    # Prefix cache hit rate vs step
    if cache_hit_rates is not None and any(r is not None for r in cache_hit_rates):
        rates = [r if r is not None else float("nan") for r in cache_hit_rates]
        ax2.step(steps, rates, where="mid", color="darkgreen", linewidth=1.5)
        ax2.fill_between(steps, rates, alpha=0.2, step="mid")
        ax2.set_ylim(-0.05, 1.05)
    else:
        ax2.text(
            0.5,
            0.5,
            "No cache hit data",
            ha="center",
            va="center",
            transform=ax2.transAxes,
        )
    ax2.set_xlabel("Step (LLM call index)")
    ax2.set_ylabel("Prefix cache hit rate")
    ax2.set_title(f"{prefix}Prefix cache hit rate vs step")
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved step curves to %s", save_path)
        plt.close()
    else:
        plt.show()


def plot_prefill_tokens_vs_time(
    call_metrics: list[dict[str, Any]],
    history_keep: int,
    *,
    instance_id: str | None = None,
    save_path: str | Path | None = None,
) -> None:
    """
    Three subplots:
      1) prefill_tokens vs prefill_time_sec (scatter)
      2) step vs prefill_time_sec + step vs decode_s (two lines)
      3) completion_tokens (decode tokens) vs decode_s

    `history_keep` is kept for backward compatibility with earlier experiments,
    but the current plotting does not apply truncation splitting.
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping plot_prefill_tokens_vs_time")
        return

    # Left: tokens scatter (only points where both token + prefill time exist)
    tokens_x: list[int | float] = []
    tokens_y: list[float] = []

    # Right: line plots (prefill always depends on prefill_time_sec; decode depends on decode_s)
    prefill_steps: list[int] = []
    prefill_times: list[float] = []
    decode_steps: list[int] = []
    decode_times: list[float] = []
    end_to_end_steps: list[int] = []
    end_to_end_times: list[float] = []
    decode_tokens_x: list[int | float] = []
    decode_tokens_y: list[float] = []

    for i, m in enumerate(call_metrics):
        step_index = i + 1
        pt = m.get("prefill_tokens")
        pt_sec = m.get("prefill_time_sec")
        decode_s = m.get("decode_s")
        completion_tokens = m.get("completion_tokens")
        total_s = m.get("total_s")
        if pt_sec is None:
            continue
        t_sec = float(pt_sec)
        try:
            pt_val = int(pt) if (pt is not None and isinstance(pt, (int, float))) else None
        except (TypeError, ValueError):
            pt_val = None
        prefill_steps.append(step_index)
        prefill_times.append(t_sec)
        if decode_s is not None:
            decode_steps.append(step_index)
            decode_times.append(float(decode_s))
            if completion_tokens is not None:
                try:
                    ct_val = int(completion_tokens) if isinstance(completion_tokens, (int, float)) else None
                except (TypeError, ValueError):
                    ct_val = None
                if ct_val is not None:
                    decode_tokens_x.append(ct_val)
                    decode_tokens_y.append(float(decode_s))

        # End-to-end time: prefer explicit total_s, else compute from prefill+decode.
        if total_s is None and decode_s is not None:
            total_s = t_sec + float(decode_s)
        if total_s is not None:
            try:
                end_to_end_steps.append(step_index)
                end_to_end_times.append(float(total_s))
            except (TypeError, ValueError):
                pass

        if pt_val is not None:
            tokens_x.append(pt_val)
            tokens_y.append(t_sec)

    prefix = f"{instance_id} — " if instance_id else ""
    fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(18, 5))

    if tokens_x and tokens_y:
        ax1.scatter(tokens_x, tokens_y, c="steelblue", label="Prefill tokens", alpha=0.7, s=24)
    ax1.set_xlabel("Prefill tokens")
    ax1.set_ylabel("Prefill time (sec)")
    ax1.set_title(f"{prefix}Prefill tokens vs prefill time")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    if prefill_steps and prefill_times:
        ax2.plot(prefill_steps, prefill_times, color="steelblue", linewidth=2.0, label="Prefill time")
    if decode_steps and decode_times:
        ax2.plot(decode_steps, decode_times, color="darkorange", linewidth=2.0, label="Decode time")
    if end_to_end_steps and end_to_end_times:
        ax2.plot(end_to_end_steps, end_to_end_times, color="purple", linewidth=2.0, label="End-to-end time")

    ax2.set_xlabel("Step (LLM call index)")
    ax2.set_ylabel("Time (sec)")
    ax2.set_title(f"{prefix}Step vs prefill/decode time")
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Decode tokens vs decode time
    if decode_tokens_x and decode_tokens_y:
        ax3.scatter(decode_tokens_x, decode_tokens_y, c="darkorange", alpha=0.7, s=24, label="Decode tokens")
    else:
        ax3.text(0.5, 0.5, "No decode token data", ha="center", va="center", transform=ax3.transAxes)
    ax3.set_xlabel("Decode tokens (completion_tokens)")
    ax3.set_ylabel("Decode time (sec)")
    ax3.set_title(f"{prefix}Decode tokens vs decode time")
    ax3.grid(True, alpha=0.3)

    plt.tight_layout()
    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        logger.info("Saved prefill tokens vs time to %s", save_path)
        plt.close()
    else:
        plt.show()


def summarize_request_curves(curves: dict[str, Any]) -> dict[str, Any]:
    """Return a short summary of step curves (for logging or reporting)."""
    steps = curves.get("steps") or []
    prefill = curves.get("prefill_tokens") or []
    rates = curves.get("cache_hit_rates")
    total_prefill = sum(p for p in prefill if isinstance(p, (int, float)))
    avg_prefill = total_prefill / len(prefill) if prefill else 0
    valid_rates = [r for r in (rates or []) if r is not None]
    avg_rate = sum(valid_rates) / len(valid_rates) if valid_rates else None
    ptimes = [t for t in (curves.get("prefill_time_secs") or []) if t is not None]
    avg_pt = sum(ptimes) / len(ptimes) if ptimes else None
    return {
        "num_steps": len(steps),
        "total_prefill_tokens": total_prefill,
        "avg_prefill_tokens_per_step": round(avg_prefill, 1),
        "avg_prefix_cache_hit_rate": round(avg_rate, 4) if avg_rate is not None else None,
        "avg_prefill_time_sec": round(avg_pt, 4) if avg_pt is not None else None,
    }


def build_call_metrics_for_plots(model: Any, agent: Any) -> list[dict[str, Any]]:
    """
    Merge model `call_metrics` with `agent.step_timings` for plotting.

    Falls back to step timings alone when the model did not record call metrics.
    """
    st = getattr(agent, "step_timings", None) or []
    cm = list(getattr(model, "call_metrics", None) or [])
    merged = merge_step_timings_into_call_metrics(cm, st)
    if not merged and st:
        merged = step_timings_to_call_metrics(st)
    return merged


__all__ = [
    "build_call_metrics_for_plots",
    "get_step_curves",
    "merge_step_timings_into_call_metrics",
    "plot_prefill_tokens_vs_time",
    "plot_step_curves",
    "step_timings_to_call_metrics",
    "summarize_request_curves",
]
