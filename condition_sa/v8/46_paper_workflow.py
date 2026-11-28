"""Workflow schematic for the paper (Fig. 1 top row, or a stand-alone Fig. 1; 2026-10-18).
Boxes and arrows only, drawn in matplotlib so it shares the style of 44_paper_figures.py.
Top row: the processing chain; bottom row: what each step yields.
Run: pixi run python v8/46_paper_workflow.py
"""
import importlib.util
import json

import pyarrow.parquet as pq

import lib

_s = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

_N = pq.ParquetFile(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet").metadata.num_rows
_M = json.loads((lib.HERE / "results" / "paper_matrix.json").read_text())
ALL = f"{_N / 1e6:.1f} M pixels, {_N * 0.09 / 1e6:.1f} Mha"
SCORED = f"{_M['n_pixels'] / 1e6:.2f} M pixels, {_M['area_Mha']:.2f} Mha"
INV = f"({_M['group_share']['invaded candidate']:.1%} of area)"
FILL = {"data": "#f0efec", "stage1": "#cde2fb", "filter": "#e4e0f7", "stage2": "#cde2fb", "out": "#ffffff"}
TOP = [("Abandoned cropland", ["Fields on 1960s 1:50 000", "topographic maps; natural",
                               "in SANLC 1990", ALL], "data"),
       ("Stage 1: trajectory", ["Annual GPP and short-", "vegetation height, 2000-2022",
                                "Mann-Kendall + Theil-Sen", "per pixel, α = 0.05"], "stage1"),
       ("NIAPS filter", ["Recovery candidates on", "NIAPS-mapped invasions are", "set apart as 'invaded candidates'"],
        "filter"),
       ("Stage 2: condition", ["AlphaEarth embeddings 2022,", "2025; k = 25. Good: stable",
                                "natural/semi-natural points.", "Bad: converted land, adjacent-",
                                "bioregion natural/semi-natural,", "NIAPS"], "stage2"),
       ("Condition class", ["95% bootstrap interval vs", "per-bioregion threshold", "→ good, indistinguishable",
                            "or severely degraded"], "stage2")]
BOTTOM = [("Scored population", ["Still natural in SANLC 2022,", "with a trajectory class, in",
                                 "reported bioregions:", SCORED], "data"),
          ("Trajectory groups", ["GPP and height up", "GPP up only · height up only", "no trend · declining"],
           "stage1"),
          ("Invaded candidates", ["Scored and reported apart", INV], "filter"),
          ("Two good pools", ["Stable natural/semi-natural", "and all", "natural/semi-natural points",
                              "(local ring: Supplement)"], "stage2"),
          ("Trajectory × state", ["Area per group and class", "2022 and 2025;", "persistence; per biome"],
           "out")]


def box(ax, x, y, w, h, title, body, kind):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.012", fc=FILL[kind],
                                ec=MUTED if kind != "out" else INK, lw=0.5))
    ax.text(x + 0.012, y + h - 0.03, title, fontsize=6.5, fontweight="bold", color=INK, va="top", ha="left")
    ax.text(x + 0.012, y + h - 0.11, "\n".join(body), fontsize=5.4, color=INK2, va="top", ha="left",
            linespacing=1.35)


def arrow(ax, a, b):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=6, lw=0.6, color=INK2,
                                 shrinkA=0, shrinkB=0))


def main():
    fig = plt.figure(figsize=(183 * MM, 62 * MM))
    draw(fig.add_axes([0, 0, 1, 1]))
    pf.save(fig, "fig1a_workflow")


def draw(ax):
    """The schematic on an axes spanning [0, 1] x [0, 1] (also used by 48_paper_fig1_combined.py)."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    W, H, G = 0.18, 0.38, 0.02
    xs = [0.01 + i * (W + G) for i in range(5)]
    yt, yb = 0.55, 0.06
    for x, (t, b, k) in zip(xs, TOP):
        box(ax, x, yt, W, H, t, b, k)
    for x, (t, b, k) in zip(xs, BOTTOM):
        box(ax, x, yb, W, H, t, b, k)
    m = H / 2
    for i in range(4):
        arrow(ax, (xs[i] + W, yt + m), (xs[i + 1], yt + m))
    for i in range(5):
        arrow(ax, (xs[i] + W / 2, yt), (xs[i] + W / 2, yb + H))


if __name__ == "__main__":
    main()
