"""Fig. 1 workflow (2026-10-19, redesigned 2026-10-24): four illustrated panels in two rows, 183 x 128 mm, all text >= 6 pt.

Layout since 2026-11-07: top row a + b (Stage 1 condition), bottom row c (Stage 2 trend) + d.
Top row
  a  study population: three equal-width boxes linked by arrows (real areas: old-field layer, still natural or
     semi-natural in SANLC 2022, reported bioregions; the same earthy steps as the nested bars of the extent figure)
  b  Stage 1: productivity (GPP) and height series of one real improving pixel with Theil-Sen trend lines, the 3 x 3
     trend rule that defines the trajectory groups (declining = one L-shaped region), and the NIAPS rule that turns
     a positive-trend pixel on a mapped invasion into an invaded candidate
Bottom row
  c  Stage 2: schematic of the reference comparison in embedding space (illustrative points, not data): the old-field
     pixel is compared with the reference pool and three contrast pools; the DoR is the mean of the per-pool DoRs
     (deploy.AGG, since 2026-11-12); the DoR formula (secondary) and the class rule (95% interval vs threshold)
  d  the trajectory x condition table, with the cells the paper is about filled and outlined
Colours come from 44_paper_figures.py (condition, trajectory, earthy steps).
Run: pixi run python v8/53_paper_workflow_v2.py   -> figures/paper/fig1a_workflow.{pdf,png}
"""
import importlib.util

import duckdb
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle
from scipy import stats

import deploy
import lib

_s = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
CG, CI, CP, GROUP = pf.C_GOOD, pf.C_IND, pf.C_POOR, pf.C_GROUP
C_CONV, C_ADJ, C_INV = "#5B5A55", "#B4B1A8", GROUP["invaded candidate"]     # contrast pools
C_TREND = pf.C_POS      # Theil-Sen lines in the trajectory blue
C_HIT = "#EFDCC3"                                                           # highlighted table cells
RAW = lib.HERE.parents[1] / "data" / "abandoned_ag_gpp_2000_2022_SA_filled.parquet"
EX = (30.74812, -30.18757)                               # a GPP-and-height-up pixel (KwaZulu-Natal)
YEARS = np.arange(2000, 2023)
NL = "\n"
W, H = 183.0, 128.0                                       # figure size, mm; the overlay axes uses the same units


def axmm(fig, x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def arrow(O, p0, p1, color=MUTED, lw=0.7, ms=7, style="-|>"):
    O.add_patch(FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=ms, lw=lw, color=color, shrinkA=0, shrinkB=0))


def panel_a(O, x0=0.0, w=52.0):
    n_all = pq.ParquetFile(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet").metadata.num_rows
    pop = pd.read_csv(lib.HERE / "results" / "paper_population.csv")
    nbio = int(((pop.scored > 0) & (pop.bioregion_id > 0)).sum())
    # whole old-field layer from the population table (fill2 rerun, 3.79 Mha); the points file predates it
    rows = [(f"Cropland on 1960s maps, natural in 1990", pop.abandoned.sum(), pf.C_NEST[0]),
            ("Not re-converted by 2022", pop.still_natural.sum(), pf.C_NEST[1]),
            (f"Reported in this study ({nbio} bioregions)", pop.scored.sum(), pf.C_NEST[2])]
    h, tops = 13.5, (119.0, 101.0, 83.0)
    for (lab, v, c), top in zip(rows, tops):
        O.add_patch(Rectangle((x0, top - h), w, h, fc=c, ec="none"))
        O.text(x0 + w / 2, top - 4.6, lab, ha="center", va="center", fontsize=6, color=pf.text_on(c), linespacing=1.1)
        O.text(x0 + w / 2, top - 9.8, f"{v / 1e3:.2f} Mha", ha="center", va="center", fontsize=7.5, fontweight="bold",
               color=pf.text_on(c))
    for t0, t1 in zip(tops[:-1], tops[1:]):
        arrow(O, (x0 + w / 2, t0 - h - 0.3), (x0 + w / 2, t1 + 0.3))


def series():
    q = (f"select {', '.join([f'GPP_{y}' for y in YEARS] + [f'SVH_{y}' for y in YEARS])} from '{RAW.as_posix()}' "
         f"where round(longitude, 5) = {EX[0]} and round(latitude, 5) = {EX[1]} limit 1")
    r = duckdb.sql(q).df().iloc[0]
    return r[[f"GPP_{y}" for y in YEARS]].to_numpy(float), r[[f"SVH_{y}" for y in YEARS]].to_numpy(float)


def spark(ax, y, lab, ticks=True):
    s, i, _, _ = stats.theilslopes(y, YEARS)
    ax.plot(YEARS, y, color=GRID, lw=0.8, zorder=1)
    ax.scatter(YEARS, y, s=3, color=MUTED, lw=0, zorder=2)
    ax.plot(YEARS, i + s * YEARS, color=C_TREND, lw=1.3, zorder=3)
    ax.set_xticks([2000, 2022], ["2000", "2022"] if ticks else ["", ""])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.tick_params(axis="x", labelsize=6, length=1.5, pad=1)
    ax.text(0.0, 1.04, lab, transform=ax.transAxes, fontsize=6.5, color=INK, va="bottom")


def panel_b_grid(ax):
    """x: GPP trend (down, none, up); y: height trend; any significant decline -> one declining region."""
    cell = {(2, 2): "both up", (2, 1): "GPP only", (1, 2): "height only", (1, 1): "stable"}
    for (gx, gy), g in cell.items():
        ax.add_patch(Rectangle((gx + 0.025, gy + 0.025), 0.95, 0.95, fc=GROUP[g], ec="none"))
    # declining: bottom row and left column, drawn as one L-shaped region
    ax.add_patch(Polygon([(0.025, 0.025), (2.975, 0.025), (2.975, 0.975), (1.025 - 0.05, 0.975), (0.975, 0.975),
                          (0.975, 2.975), (0.025, 2.975)], fc=GROUP["degrading"], ec="none"))
    lab = {(2, 2): f"GPP and{NL}height up", (2, 1): f"GPP{NL}up only", (1, 2): f"Height{NL}up only",
           (1, 1): f"No{NL}significant{NL}trend"}
    for (gx, gy), t in lab.items():
        c = GROUP[cell[(gx, gy)]]
        ax.text(gx + 0.5, gy + 0.5, t, ha="center", va="center", fontsize=6, color=pf.text_on(c), linespacing=1.05)
    ax.text(1.5, 0.5, "Declining", ha="center", va="center", fontsize=6.5, fontweight="bold",
            color=pf.text_on(GROUP["degrading"]))
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 3)
    ax.set_xticks([0.5, 1.5, 2.5], ["↓", "–", "↑"])
    ax.set_yticks([0.5, 1.5, 2.5], ["↓", "–", "↑"])
    ax.tick_params(length=0, labelsize=7, pad=1)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xlabel("Productivity (GPP) trend", fontsize=6.5, labelpad=1)
    ax.set_ylabel("Height trend", fontsize=6.5, labelpad=1)
    ax.set_aspect("equal")
    # invaded rule: the three "up" cells together
    ax.add_patch(Polygon([(1, 3), (3, 3), (3, 1), (2, 1), (2, 2), (1, 2)], fc="none", ec=C_INV, lw=1.0, ls=(0, (3, 1.5)),
                         zorder=5, clip_on=False))


def panel_c(ax):
    rng = np.random.default_rng(3)
    good = rng.normal([0.72, 0.68], 0.075, (60, 2))
    conv = rng.normal([0.22, 0.3], 0.075, (60, 2))
    adj = rng.normal([0.8, 0.18], 0.05, (20, 2))
    inv = rng.normal([0.24, 0.8], 0.045, (14, 2))
    p = np.array([0.42, 0.5])
    pools = {"ref": (good, CG), "conv": (conv, C_CONV), "adj": (adj, C_ADJ), "inv": (inv, C_INV)}
    dist = {k: np.sort(np.hypot(*(P - p).T))[:5].mean() for k, (P, _) in pools.items()}
    best = min((k for k in dist if k != "ref"), key=dist.get)         # contrast pool with the lowest DoR
    for P, c in (v for v in pools.values()):
        ax.scatter(P[:, 0], P[:, 1], s=3.5, color=c, lw=0, alpha=0.9, zorder=2)
    for k, (P, c) in pools.items():
        for q in P[np.argsort(np.hypot(*(P - p).T))[:5]]:
            hit = k == best                                           # near-minimum (2026-11-22): the lowest DoR dominates
            ax.plot([p[0], q[0]], [p[1], q[1]], color=c, lw=1.0 if (hit or k == "ref") else 0.4,
                    alpha=0.95 if (hit or k == "ref") else 0.7, zorder=1)
    ax.scatter(*p, s=40, marker="*", color=INK, zorder=4, lw=0)
    for txt, xy, c, va in ((f"Reference: stable untransformed,{NL}> {deploy.OLD_M / 1000:g} km from old fields, not invaded", (0.76, 0.95), CG, "bottom"),
                           (f"Contrast:{NL}converted", (0.2, 0.1), C_CONV, "top"),
                           (f"Contrast:{NL}adjacent bioregion", (0.8, 0.07), "#6F6D66", "top"),
                           (f"Contrast:{NL}invaded (NIAPS)", (0.2, 0.9), C_INV, "bottom")):
        ax.text(*xy, txt, ha="center", va=va, fontsize=6, color=c, linespacing=1.05)
    ax.text(0.45, 0.43, f"Old-field{NL}pixel", ha="left", va="top", fontsize=6, color=INK, linespacing=1.05,
            path_effects=pf.HALO)
    ax.set_xlim(0, 1.05)
    ax.set_ylim(-0.2, 1.12)
    ax.axis("off")


def panel_c_rule(ax):
    thr = 0.5
    ax.plot([thr, thr], [-0.4, 2.45], color=INK2, lw=0.6, ls=(0, (2, 1.5)))
    for y, (lo, hi), c, lab in ((2, (0.6, 0.86), CG, "Near-natural"), (1, (0.38, 0.62), CI, "Indeterminate"),
                                (0, (0.12, 0.38), CP, "Severely degraded")):
        ax.plot([lo, hi], [y, y], color=c, lw=2.4, solid_capstyle="butt")
        ax.scatter([(lo + hi) / 2], [y], s=7, color="white", edgecolor=c, lw=0.6, zorder=3)
        ax.text(1.05, y, lab, ha="left", va="center", fontsize=6, color=INK, clip_on=False)
    ax.text(thr, 2.55, "Threshold", ha="center", va="bottom", fontsize=6, color=INK2)
    ax.set_xlim(0, 1.0)
    ax.set_ylim(-0.5, 3.0)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.spines["left"].set_visible(False)
    ax.set_xlabel(f"lower DoR ← → higher DoR{NL}(bars: 95% uncertainty interval)", fontsize=6, color=INK2, labelpad=2, linespacing=1.1)


def panel_d(ax):
    rows = ["both up", "GPP only", "height only", "invaded candidate", "stable", "degrading"]
    cols = [(CG, "Near-natural"), (CI, "Indeterminate"), (CP, f"Severely{NL}degraded")]
    n = len(rows)
    # row colour bars as thick on the page as the column bars (user, 2026-11-15): convert the column bars'
    # 0.14 y-units to x-units with the axes' mm-per-unit (axes 81 x 56 mm; limits set below)
    bw = 0.14 * (56.0 / (n + 2.7)) / (81.0 / 5.12)
    for i, g in enumerate(rows):
        y = n - 1 - i
        # row headers styled like the column headers (2026-11-14 reviewer: read as a legend): colour bar next to
        # the grid, label right-aligned against it
        ax.add_patch(Rectangle((-0.03 - bw - 0.06, y + 0.03), bw, 0.94, fc=GROUP[g], ec="none"))
        ax.text(-0.03 - bw - 0.12, y + 0.5, pf.LABEL[g], ha="right", va="center", fontsize=6, color=INK)
        for j in range(3):
            hit = j == 2 and i < 3
            ax.add_patch(Rectangle((j + 0.03, y + 0.03), 0.94, 0.94, fc=C_HIT if hit else "#F4F3EF", ec="none"))
    for j, (c, lab) in enumerate(cols):
        ax.add_patch(Rectangle((j + 0.03, n + 0.12), 0.94, 0.14, fc=c, ec="none"))
        ax.text(j + 0.5, n + 0.34, lab, ha="center", va="bottom", fontsize=6, color=INK, linespacing=1.05)
    ax.add_patch(Rectangle((2.0, 3.0), 1.0, 3.0, fc="none", ec=CP, lw=1.0))
    ax.text(3.0, -0.25, f"Positive trend but still{NL}severely degraded", ha="right", va="top", fontsize=6,
            fontweight="bold", color="#7E4A14", linespacing=1.15)
    ax.set_xlim(-2.0, 3.12)
    ax.set_ylim(-1.3, n + 1.4)
    ax.axis("off")


def main():
    """Layout since 2026-11-07 (condition = Stage 1, trend = Stage 2, as in the reordered Methods):
    top row a population + b Stage 1 condition; bottom row c Stage 2 trend + d table."""
    fig = plt.figure(figsize=(W * MM, H * MM))
    O = fig.add_axes([0, 0, 1, 1])
    O.set_xlim(0, W)
    O.set_ylim(0, H)
    O.axis("off")
    panel_a(O)
    # b: Stage 1, condition (top right) ------------------------------
    bx, by = 57.0, 64.0
    O.text(bx + 1, by + 54.6, r"$\mathrm{DoR}=\dfrac{m_{\mathrm{con}}}{m_{\mathrm{ref}}+m_{\mathrm{con}}}$", fontsize=6,
           color="#8A8880", ha="left", va="center")
    O.text(bx + 21, by + 54.6, f"m: mean embedding distance to the {deploy.K} nearest reference (ref) or contrast (con) points.{NL}"
                             f"One DoR per contrast pool; a near-minimum of them (power mean, exponent −10) is the DoR of the pixel.", fontsize=6, color="#8A8880",
           va="center", linespacing=1.1)
    panel_c(axmm(fig, bx + 1, by + 2, 58, 45))
    panel_c_rule(axmm(fig, bx + 63, by + 16, 15, 24))
    # c: Stage 2, trend (bottom left) ---------------------------------
    gpp, svh = series()
    spark(axmm(fig, 2, 36, 33, 12), gpp, "Productivity (GPP)", ticks=False)
    spark(axmm(fig, 2, 12, 33, 12), svh, "Short-vegetation height")
    O.text(2, 5.5, "Dark line: Theil–Sen trend", fontsize=6, color=INK2, va="top")
    arrow(O, (36.5, 35), (42.5, 35))
    panel_b_grid(axmm(fig, 46, 12, 33, 33))
    O.add_patch(Rectangle((82, 30), 18.5, 13, fc=C_INV, ec="none"))
    O.text(91.25, 36.5, f"Invaded{NL}candidate", ha="center", va="center", fontsize=6.5, fontweight="bold",
           color=pf.text_on(C_INV), linespacing=1.05)
    O.text(91.25, 27.5, f"Positive trend{NL}on a NIAPS-{NL}mapped invasion", ha="center", va="top", fontsize=6,
           color=INK2, linespacing=1.1)
    arrow(O, (79.6, 36.5), (81.7, 36.5), color=C_INV, lw=0.9)
    # d -------------------------------------------------------------
    panel_d(axmm(fig, 102, 4, 81, 56))
    # headers and flow arrows
    for x, t, s in ((0.0, "Old fields", "a"), (bx, "Stage 1: condition, 2022", "b"),
                    (0.0, "Stage 2: trend, 2000–2022", "c"), (102.0, "Trend × condition", "d")):
        yy = 126.5 if s in "ab" else 63.5
        O.text(x, yy, s, fontsize=8.5, fontweight="bold", color=INK, va="top")
        O.text(x + 4.2, yy - 0.8, t, fontsize=7, color=INK, va="top")
    arrow(O, (52.8, 76.3), (bx + 1.6, 76.3))         # study population (last box) -> Stage 1
    O.plot([0, W], [65.5, 65.5], color=GRID, lw=0.6)
    pf.save(fig, "fig1a_workflow")


if __name__ == "__main__":
    main()
