#!/usr/bin/env python3
"""
plot_session_comparison.py — Visualize how Search-R1 (NQ/HotpotQA) and
BrowseComp-Plus sessions differ in reasoning turns and retrieval calls.

Produces a 4-panel figure:
  (A) reasoning-turns distribution (overlaid histograms, shared axis)
  (B) search-calls distribution (overlaid histograms)
  (C) CDF of searches per session (shows the long tail / iteration wall)
  (D) summary stats table

Search-R1 data  : AGInf-Mem records-1.jsonl (Qwen2.5 Search-R1 on NQ/HotpotQA)
BrowseComp-Plus : this repo's A_500 collection (minimax, e5 IVF retrieval)
"""

from __future__ import annotations

import json
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEARCH_R1 = "/opt/mosaic-ae/AGInf-Mem/data/search-r1/records-1.jsonl"
BROWSECOMP = "runs/e5_ivf_wiki/fanoutqa_500/records.clean.jsonl"
LABEL_SR = "Search-R1 (NQ/HotpotQA, native)"
LABEL_BC = "FanOutQA (BrowseComp-Plus workflow, 60-iter)"

C_SR = "#4C78A8"   # Search-R1 blue
C_BC = "#E45756"   # BrowseComp red


def load(path):
    recs = [json.loads(l) for l in open(path) if l.strip()]
    turns, searches = [], []
    for r in recs:
        turns.append(len(r.get("trace_turns", [])))
        c = r.get("num_searches")
        if not isinstance(c, int):
            c = sum(len(t.get("searches") or []) for t in r.get("trace_turns", []))
        searches.append(c)
    return np.array(turns), np.array(searches)


def stat_row(name, arr):
    a = sorted(arr)
    n = len(a)
    return [name, n, min(a), int(st.median(a)), round(st.mean(a), 1),
            a[int(n * 0.9)], max(a)]


def main():
    sr_t, sr_s = load(SEARCH_R1)
    bc_t, bc_s = load(BROWSECOMP)

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle("Search-R1 vs FanOutQA (BrowseComp-Plus workflow) — reasoning turns & retrieval calls per session",
                 fontsize=14, fontweight="bold")

    # (A) reasoning turns
    ax = axes[0, 0]
    bins = np.arange(0, 63, 2)
    ax.hist(sr_t, bins=bins, alpha=0.75, color=C_SR, label=f"{LABEL_SR}\n(N={len(sr_t)})", edgecolor="white", linewidth=0.3)
    ax.hist(bc_t, bins=bins, alpha=0.65, color=C_BC, label=f"{LABEL_BC}\n(N={len(bc_t)})", edgecolor="white", linewidth=0.3)
    ax.axvline(sr_t.mean(), color=C_SR, ls="--", lw=1.5)
    ax.axvline(bc_t.mean(), color=C_BC, ls="--", lw=1.5)
    ax.set_title("(A) Reasoning turns per session", fontweight="bold")
    ax.set_xlabel("number of reasoning turns"); ax.set_ylabel("# sessions")
    ax.legend(fontsize=8); ax.grid(alpha=0.25)
    ax.annotate(f"Search-R1\nmean={sr_t.mean():.1f}", (sr_t.mean()+1, ax.get_ylim()[1]*0.75),
                color=C_SR, fontsize=9, ha="left")
    ax.annotate(f"FanOutQA mean={bc_t.mean():.1f}\n(60-iter cap, long tail)", (bc_t.mean(), ax.get_ylim()[1]*0.55),
                color=C_BC, fontsize=9, ha="right")

    # (B) search calls
    ax = axes[0, 1]
    binsb = np.arange(0, 135, 4)
    ax.hist(sr_s, bins=binsb, alpha=0.75, color=C_SR, label="Search-R1", edgecolor="white", linewidth=0.3)
    ax.hist(bc_s, bins=binsb, alpha=0.65, color=C_BC, label="FanOutQA", edgecolor="white", linewidth=0.3)
    ax.axvline(sr_s.mean(), color=C_SR, ls="--", lw=1.5)
    ax.axvline(bc_s.mean(), color=C_BC, ls="--", lw=1.5)
    ax.set_title("(B) Retrieval (search) calls per session", fontweight="bold")
    ax.set_xlabel("number of search calls"); ax.set_ylabel("# sessions")
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    ax.annotate(f"mean={sr_s.mean():.1f}", (sr_s.mean()+2, ax.get_ylim()[1]*0.8), color=C_SR, fontsize=9)
    ax.annotate(f"mean={bc_s.mean():.1f}\nmax={bc_s.max()} (parallel waves\npack many searches/turn)",
                (bc_s.mean()+4, ax.get_ylim()[1]*0.5), color=C_BC, fontsize=9)

    # (C) CDF of searches
    ax = axes[1, 0]
    for arr, c, lab in [(sr_s, C_SR, "Search-R1"), (bc_s, C_BC, "FanOutQA")]:
        xs = np.sort(arr); ys = np.arange(1, len(xs)+1)/len(xs)
        ax.step(xs, ys, where="post", color=c, lw=2, label=lab)
    ax.set_title("(C) Cumulative distribution of search calls", fontweight="bold")
    ax.set_xlabel("search calls per session (log scale)"); ax.set_ylabel("fraction of sessions ≤ x")
    ax.set_xscale("symlog"); ax.set_xlim(0, 140)
    ax.legend(fontsize=9); ax.grid(alpha=0.25)
    ax.annotate("Search-R1: ~90% of sessions\nfinish in ≤2 searches",
                (2, 0.6), color=C_SR, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=C_SR), xytext=(4, 0.45))
    ax.annotate("FanOutQA: broad spread,\nmedian ~25, tail to 129",
                (30, 0.5), color=C_BC, fontsize=9,
                arrowprops=dict(arrowstyle="->", color=C_BC), xytext=(3, 0.8))

    # (D) summary table
    ax = axes[1, 1]; ax.axis("off")
    cols = ["dataset", "N", "min", "median", "mean", "p90", "max"]
    rows = [
        ["", "", "", "TURNS", "", "", ""],
        stat_row("Search-R1", sr_t),
        stat_row("FanOutQA", bc_t),
        ["", "", "", "SEARCHES", "", "", ""],
        stat_row("Search-R1", sr_s),
        stat_row("FanOutQA", bc_s),
    ]
    tbl = ax.table(cellText=rows, colLabels=cols, loc="center", cellLoc="center")
    tbl.auto_set_font_size(False); tbl.set_fontsize(10); tbl.scale(1, 1.8)
    for j in range(len(cols)):
        tbl[0, j].set_facecolor("#333"); tbl[0, j].get_text().set_color("white")
    for i in (1, 4):
        for j in range(len(cols)):
            tbl[i+1, j].set_facecolor("#EFEFEF"); tbl[i+1, j].set_facecolor("#EFEFEF")
    ax.set_title("(D) Summary statistics", fontweight="bold", y=0.82)
    ratio = bc_s.mean()/sr_s.mean()
    ax.text(0.5, 0.06,
            f"Same BrowseComp-Plus workflow, harder task: FanOutQA issues ~{ratio:.0f}x more\n"
            f"retrieval calls per session than native Search-R1 (single-hop QA)",
            ha="center", fontsize=10, style="italic", color="#333", transform=ax.transAxes)

    plt.tight_layout(rect=[0, 0, 1, 0.96])
    out = Path("runs/session_comparison.png")
    plt.savefig(out, dpi=140, bbox_inches="tight")
    print(f"saved -> {out}")
    print(f"search-ratio BrowseComp/Search-R1 = {ratio:.1f}x  |  turn-ratio = {bc_t.mean()/sr_t.mean():.1f}x")


if __name__ == "__main__":
    main()
