"""Shared publication-grade plotting style for Mosaic ASPLOS '27 AE figures.

Migrated from the paper's camera-ready plotting suite so every AE-generated
figure uses the exact same palette, hatching, marker grammar, typography, and
multi-format vector/raster export (PDF, SVG, PNG) without requiring LaTeX.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.ticker import ScalarFormatter


# Canonical ordering across the entire paper; missing systems never shift styles.
SYSTEM_ORDER = [
    "sglang",
    "vllm",
    "continuum",
    "ta",
    "hedrarag",
    "vectorliterag",
    "prism",
    "mosaic",
]

SYSTEM_LABELS: Dict[str, str] = {
    "sglang": "SGLang",
    "vllm": "vLLM",
    "continuum": "Continuum",
    "ta": "ThunderAgent",
    "hedrarag": "HedraRAG",
    "vectorliterag": "VectorLiteRAG",
    "prism": "Prism",
    "mosaic": "Mosaic",
}

COMPACT_SYSTEM_LABELS: Dict[str, str] = {
    "sglang": "SGLang",
    "vllm": "vLLM",
    "continuum": "Cont.",
    "ta": "TA",
    "hedrarag": "HRAG",
    "vectorliterag": "VLite",
    "prism": "Prism",
    "mosaic": "Mosaic",
}

LINE_STYLES: Dict[str, Dict[str, str]] = {
    "sglang":        {"color": "#4477AA", "marker": "o", "linestyle": "-"},
    "vllm":          {"color": "#EE6677", "marker": "s", "linestyle": "--"},
    "continuum":     {"color": "#228833", "marker": "^", "linestyle": "-."},
    "ta":            {"color": "#B89C22", "marker": "v", "linestyle": ":"},
    "hedrarag":      {"color": "#008899", "marker": "p", "linestyle": "--"},
    "vectorliterag": {"color": "#666666", "marker": "x", "linestyle": "-."},
    "prism":         {"color": "#332288", "marker": "*", "linestyle": "--"},
    "mosaic":        {"color": "#AA3377", "marker": "D", "linestyle": "-"},
}

HATCHES: Dict[str, str] = {
    "sglang":        "//",
    "vllm":          "\\\\",
    "continuum":     "xx",
    "ta":            "..",
    "hedrarag":      "--",
    "vectorliterag": "++",
    "prism":         "oo",
    "mosaic":        "",
}

FILL_WHITE_MIX = 0.45

# Single-column and double-column widths matching ACM/ASPLOS two-column layout.
SINGLE_COL_WIDTH = (7.0 - 0.33) / 2.0  # 3.335 in
DOUBLE_COL_WIDTH = 7.0

TICK_SIZE = 7.0
LABEL_SIZE = 7.5
TITLE_SIZE = 7.5
LEGEND_SIZE = 6.5
ANNOTATION_SIZE = 6.5


def configure_paper_style(font_family: str = "DejaVu Sans") -> None:
    """Apply the paper's typography, spine, and vector-export defaults."""
    plt.rcParams.update({
        "font.family": font_family,
        "font.size": LABEL_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "axes.titlesize": TITLE_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
        "text.usetex": False,
        "mathtext.fontset": "custom",
        "mathtext.rm": font_family,
        "mathtext.it": font_family,
        "mathtext.bf": font_family + ":bold",
        "mathtext.sf": font_family,
        "mathtext.cal": font_family,
        "mathtext.tt": font_family,
        "axes.unicode_minus": False,
        "axes.spines.top": True,
        "axes.spines.right": True,
        "axes.linewidth": 0.55,
        "axes.edgecolor": "#555555",
        "hatch.linewidth": 0.40,
        "pdf.fonttype": 42,
        "pdf.use14corefonts": False,
        "ps.fonttype": 42,
        "savefig.facecolor": "white",
    })


def bar_fill_color(system: str, mix: float = FILL_WHITE_MIX) -> str:
    """Soften the method's line hue with white while keeping an opaque fill."""
    base = LINE_STYLES.get(system, {"color": "#888888"})["color"]
    return to_hex([(1.0 - mix) * c + mix for c in to_rgb(base)])


def bar_style(system: str) -> Dict[str, object]:
    """Return consistent matplotlib bar/Patch kwargs for an evaluated system."""
    return {
        "facecolor": bar_fill_color(system),
        "hatch": HATCHES.get(system, ""),
        "edgecolor": "#333333",
        "linewidth": 0.45,
    }


def line_plot_kwargs(system: str) -> Dict[str, object]:
    """Return consistent matplotlib Line2D kwargs for an evaluated system."""
    st = LINE_STYLES.get(system, {"color": "#888888", "marker": "o", "linestyle": "-"})
    is_mosaic = system == "mosaic"
    return {
        "color": st["color"],
        "marker": st["marker"],
        "linestyle": st["linestyle"],
        "linewidth": 1.4 if is_mosaic else 1.1,
        "markersize": 4.4 if system == "prism" else 3.6,
        "markeredgewidth": 0.55,
        "markeredgecolor": "white" if st["marker"] != "x" else st["color"],
        "zorder": 4 if is_mosaic else 3,
    }


def short_number(value: float, _pos: int = 0) -> str:
    """Format large tick values compactly (e.g., 2500 -> '2.5k')."""
    if abs(value) >= 1000:
        return f"{value / 1000.0:g}k"
    return f"{value:g}"


class MilliRateFormatter(ScalarFormatter):
    """Display x10^-3 scientific multiplier in the configured font."""

    def get_offset(self) -> str:
        return r"$\times 10^{-3}$" if self.orderOfMagnitude == -3 else super().get_offset()


def style_axes(ax: plt.Axes, *, grid_axis: str = "y", x_tick_len: float = 2.0) -> None:
    """Apply clean publication-grade spines, ticks, and light gridlines."""
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.55)
        spine.set_edgecolor("#555555")
    ax.set_axisbelow(True)
    if grid_axis:
        ax.grid(axis=grid_axis, color="#E4E4E4", linewidth=0.45)
    ax.tick_params(which="major", labelsize=TICK_SIZE, length=2.2, width=0.55, pad=1.8)
    ax.tick_params(axis="x", length=x_tick_len)


def save_figure(fig: plt.Figure, out_stem: Path, dpi: int = 300) -> None:
    """Export PDF, path-outlined SVG (font-safe), and 300-DPI PNG."""
    out_stem.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_stem.with_suffix(".pdf"), bbox_inches="tight", pad_inches=0.03)
    with plt.rc_context({"svg.fonttype": "path"}):
        fig.savefig(out_stem.with_suffix(".svg"), bbox_inches="tight", pad_inches=0.03)
    fig.savefig(out_stem.with_suffix(".png"), dpi=dpi, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)
    print(f"[AE PLOT] Wrote {out_stem}.{{pdf,svg,png}}")
