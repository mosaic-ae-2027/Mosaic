#!/usr/bin/env python3
"""
plot_token_distribution.py — Visualize input (prompt) vs output (completion)
token distributions per session for the cleaned FanOutQA-500 collection.

Prompt tokens are cumulative (each turn re-sends the full history incl. <think>,
per MiniMax interleaved-thinking), so they grow super-linearly with turns and
dwarf completion tokens. Prefix caching offsets most of the prompt cost.
"""
from __future__ import annotations
import json, statistics as st
from pathlib import Path
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REC = "runs/e5_ivf_wiki/fanoutqa_500/records.clean.jsonl"
C_IN, C_OUT, C_CACHE = "#4C78A8", "#E45756", "#59A14F"

recs = [json.loads(l) for l in open(REC)]
P = np.array([r["llm_usage"].get("prompt_tokens", 0) for r in recs])
C = np.array([r["llm_usage"].get("completion_tokens", 0) for r in recs])
CACHE = np.array([r["llm_usage"].get("cached_tokens", 0) for r in recs])
T = np.array([len(r["trace_turns"]) for r in recs])

fig, ax = plt.subplots(2, 2, figsize=(15, 10))
fig.suptitle(f"Input vs Output token distribution per session — FanOutQA-500 (cleaned, N={len(recs)}, MiniMax-M2.7)",
             fontsize=14, fontweight="bold")

# (A) histogram of prompt vs completion (log-x)
a = ax[0, 0]
bins = np.logspace(2.5, 6.5, 40)
a.hist(P, bins=bins, alpha=0.7, color=C_IN, label=f"input/prompt (mean {P.mean():,.0f})")
a.hist(C, bins=bins, alpha=0.7, color=C_OUT, label=f"output/completion (mean {C.mean():,.0f})")
a.set_xscale("log"); a.set_title("(A) Per-session token histogram (log-x)", fontweight="bold")
a.set_xlabel("tokens per session"); a.set_ylabel("# sessions"); a.legend(); a.grid(alpha=0.25)

# (B) box/violin comparison (log-y)
a = ax[0, 1]
data = [P, CACHE, C]
parts = a.violinplot(data, showmedians=True, widths=0.8)
for pc, col in zip(parts["bodies"], [C_IN, C_CACHE, C_OUT]):
    pc.set_facecolor(col); pc.set_alpha(0.6)
a.set_yscale("log"); a.set_xticks([1, 2, 3]); a.set_xticklabels(["prompt\n(input)", "cached\n(of prompt)", "completion\n(output)"])
a.set_title("(B) Distribution spread (log-y, violin+median)", fontweight="bold")
a.set_ylabel("tokens per session (log)"); a.grid(alpha=0.25, axis="y")

# (C) tokens vs turns scatter — shows prompt explosion with turns
a = ax[1, 0]
a.scatter(T, P, s=14, alpha=0.5, color=C_IN, label="prompt (input)")
a.scatter(T, C, s=14, alpha=0.5, color=C_OUT, label="completion (output)")
a.set_yscale("log"); a.set_title("(C) Tokens vs reasoning turns", fontweight="bold")
a.set_xlabel("reasoning turns"); a.set_ylabel("tokens (log)"); a.legend(); a.grid(alpha=0.25)
a.annotate("prompt grows super-linearly:\neach turn re-sends full history + <think>",
           (T.max()*0.35, P.max()*0.5), color=C_IN, fontsize=9)

# (D) summary table + cache note
a = ax[1, 1]; a.axis("off")
def row(name, x):
    xs = sorted(x); n = len(xs)
    return [name, f"{min(xs):,}", f"{int(st.median(xs)):,}", f"{st.mean(xs):,.0f}",
            f"{xs[int(n*0.9)]:,}", f"{max(xs):,}"]
rows = [row("prompt (input)", P), row("cached", CACHE), row("completion (output)", C)]
tbl = a.table(cellText=rows, colLabels=["metric", "min", "median", "mean", "p90", "max"],
              loc="center", cellLoc="center")
tbl.auto_set_font_size(False); tbl.set_fontsize(9.5); tbl.scale(1, 2.0)
for j in range(6):
    tbl[0, j].set_facecolor("#333"); tbl[0, j].get_text().set_color("white")
a.set_title("(D) Summary (tokens per session)", fontweight="bold", y=0.80)
hit = 100 * CACHE.sum() / P.sum()
a.text(0.5, 0.12,
       f"total input={P.sum()/1e6:,.0f}M  output={C.sum()/1e6:,.1f}M   (input ≈ {P.mean()/C.mean():.0f}x output)\n"
       f"prefix-cache hit rate = {hit:.0f}% → effective new input ≈ {(P.sum()-CACHE.sum())/1e6:,.0f}M tokens\n"
       f"output is small & stable ({C.mean():,.0f}/session); input dominates cost and grows with turns",
       ha="center", fontsize=10, style="italic", color="#333", transform=a.transAxes)

plt.tight_layout(rect=[0, 0, 1, 0.96])
out = Path("runs/token_distribution.png")
plt.savefig(out, dpi=140, bbox_inches="tight")
print("saved ->", out)
