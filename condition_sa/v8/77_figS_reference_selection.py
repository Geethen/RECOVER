"""Supplementary figure: how the reference and contrast points of the condition score are chosen (co-author request,
2026-11-07: "illustrate the decision rules for selecting reference points ... local vs bioregion reference points vs
close in embedding space, 8 km, 3 km buffer").

  a  the pools, built once per bioregion: the reference pool (untransformed -> stable -> > 3 km from old fields ->
     not invaded -> >= MIN_STABLE left) and the three contrast pools (converted, adjacent bioregions, invaded)
  b  the steps for one old-field pixel: bioregion scope (reported; local ring = sensitivity analysis); the 3 km
     exclusion around the pixel; the K nearest in embedding space; mean of the DoRs; class
  Numbers (K, cut, adjacent distance, minimum pool size) are read from deploy.py (2026-11-13: config nested_inv).
  c  plan view of b's spatial rules (illustrative points, not data)
Rules as deployed (deploy.py, 41_v8_local.py). Colours from 44_paper_figures.py / 53_paper_workflow_v2.py.
Run: pixi run python v8/77_figS_reference_selection.py  -> figures/paper/figS10_reference_selection.{pdf,png}
"""
import importlib.util

import numpy as np
from matplotlib.patches import Circle, FancyArrowPatch, FancyBboxPatch, Rectangle

import deploy
import lib

_s = importlib.util.spec_from_file_location("pf", lib.HERE / "44_paper_figures.py")
pf = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pf)
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
CG = pf.C_GOOD
C_CONV, C_ADJ, C_INV = "#5B5A55", "#B4B1A8", pf.C_GROUP["invaded candidate"]
C_OLD = pf.C_NEST[2]                       # old fields (purple, as in the extent figure)
C_NO = "#B23A2E"                           # "no" exits
TINT = "#F4F3EF"                           # step boxes
NL = "\n"
K, PCT, ADJ, MINP = deploy.K, round(100 * deploy.CUT), f"{deploy.ADJ_KM:g}", deploy.MIN_STABLE
OLD = deploy.OLD_M / 1000   # 2026-11-23: old-field rule (2 km under v3_k25; was hardcoded 3 km); the pixel exclusion stays 3 km
COMB = ("their power mean" + NL + "(exponent " + deploy.AGG[5:].replace("-", "−") + ", near the minimum) is the score") if str(deploy.AGG).startswith("pmean") else "their mean is the score"
W, H = 183.0, 150.0


def axmm(fig, x0, y0, w, h):
    return fig.add_axes([x0 / W, y0 / H, w / W, h / H])


def arrow(O, p0, p1, color=MUTED, lw=0.7, ms=7, ls="-"):
    O.add_patch(FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=ms, lw=lw, color=color, shrinkA=0,
                                shrinkB=0, linestyle=ls))


def box(O, x, y, w, h, txt, fc=TINT, ec="none", bold=False, fs=6, tc=None, lw=0.6):
    """Rounded box with its top-left corner at (x, y)."""
    O.add_patch(FancyBboxPatch((x, y - h), w, h, boxstyle="round,pad=0,rounding_size=1.2", fc=fc, ec=ec, lw=lw))
    O.text(x + w / 2, y - h / 2, txt, ha="center", va="center", fontsize=fs, color=tc or pf.text_on(fc),
           fontweight="bold" if bold else "normal", linespacing=1.12)


def yesno(O, x, y, s, color, ha="left"):
    O.text(x, y, s, fontsize=5.5, color=color, ha=ha, va="center", style="italic")


# ---------------------------------------------------------------- a: pools, once per bioregion
def panel_a(O, top=136.0):
    w, h, gap = 20.0, 15.0, 4.0
    steps = [f"Untransformed{NL}sample points{NL}in the bioregion",
             f"Stable? Year-to-{NL}year variability{NL}≤ {PCT}th percentile{NL}of cropland",
             f"More than {OLD:g} km{NL}from every{NL}old-field pixel?",
             f"Not an{NL}invaded point{NL}(NIAPS)?",
             f"{MINP} or more{NL}points left?"]
    exits = [None, "No: not used", "No: not used", "No: not used", f"No: bioregion{NL}not reported"]
    xs = [i * (w + gap) for i in range(len(steps))]
    for i, (x, t, e) in enumerate(zip(xs, steps, exits)):
        box(O, x, top, w, h, t)
        if i:
            arrow(O, (x - gap + 0.3, top - h / 2), (x - 0.3, top - h / 2))
            if i > 1:
                yesno(O, x - gap + 0.6, top - h / 2 + 2.0, "yes", INK2)
        if e:
            arrow(O, (x + w / 2, top - h - 0.3), (x + w / 2, top - h - 4.5), color=C_NO, lw=0.6, ms=6)
            O.text(x + w / 2, top - h - 5.3, e, ha="center", va="top", fontsize=5.5, color=C_NO, linespacing=1.05)
    xr = xs[-1] + w + gap
    arrow(O, (xr - gap + 0.3, top - h / 2), (xr - 0.3, top - h / 2))
    yesno(O, xr - gap + 0.6, top - h / 2 + 2.0, "yes", INK2)
    box(O, xr, top, 12.5, h, f"Refer-{NL}ence{NL}pool", fc=CG, bold=True, fs=6.0)
    O.text(0, top - h - 13.5, "Stability: the point's year-to-year variability (2017–2025), compared with the"
           f"{NL}bioregion's cropland points. Old fields: all mapped old-field pixels, assessed or not.",
           fontsize=5.5, color=INK2, va="top", linespacing=1.15)
    # contrast pools
    cx, cw, ch = 137.0, 46.0, 9.2
    O.text(cx, top + 1.0, "Contrast pools (degraded ends)", fontsize=6, color=INK, va="bottom", fontweight="bold")
    for k, (t, c) in enumerate(((f"Converted: cropland and built-up{NL}points of the bioregion", C_CONV),
                                (f"Adjacent bioregions: untransformed points{NL}≥ {ADJ} km inside their boundary (≤ 2,000)",
                                 C_ADJ),
                                (f"Invaded: core NIAPS points of the{NL}bioregion (used only if {MINP} or more)", C_INV))):
        box(O, cx, top - k * (ch + 1.6), cw, ch, t, fc=c, fs=5.6)


# ---------------------------------------------------------------- b: steps for one old-field pixel
def panel_b(O, top=88.0):
    x0, w = 0.0, 50.0
    # step 1: scope. Bioregion scope is reported; the local ring is a sensitivity analysis (dashed)
    box(O, x0, top, w, 13.0, f"Bioregion-wide references (reported):{NL}reference and converted points{NL}of the pixel's bioregion",
        fc=CG)
    lx = x0 + w + 3.8
    box(O, lx, top + 1.0, 26.0, 19.0, f"Sensitivity analysis:{NL}local references, a local{NL}buffer of 8 km, widened{NL}until {MINP} reference and {MINP}{NL}"
        f"converted points lie beyond{NL}3 km (at most the{NL}bioregion's extent)", fc="white", ec=INK2, lw=0.5,
        tc=INK, fs=5.6)
    arrow(O, (lx - 0.3, top - 6.5), (x0 + w + 0.3, top - 6.5), color=INK2, lw=0.6, ms=6, ls=(0, (2, 1.5)))
    # steps 2-4
    y2 = top - 13.0
    y3 = top - 22.0
    arrow(O, (x0 + w / 2, y2 - 0.3), (x0 + w / 2, y3 - 0.3))
    steps = [("Drop every point (all pools) within 3 km of the pixel (exclusion zone)", TINT),
             (f"In each pool: the {K} points nearest in feature space,{NL}not the {K} nearest in geographic space "
              f"(mean distance m)", TINT),
             (f"One DoR per contrast pool; {COMB};{NL}95% uncertainty interval vs threshold gives the class "
              f"(Fig. 1b)", TINT)]
    hh = (7.0, 9.0, 9.0)
    for k, ((t, c), h) in enumerate(zip(steps, hh)):
        box(O, x0, y3, 80.0, h, t, fc=c)
        y3 -= h
        if k < 2:
            arrow(O, (x0 + 40, y3 - 0.3), (x0 + 40, y3 - 2.7))
            y3 -= 3.0
    O.text(x0, y3 - 1.5, "Adjacent-bioregion and invaded pools are the same for bioregion-wide and local references.", fontsize=5.5,
           color=INK2, va="top")


C_IND_LIGHT = "#E9E6DD"


# ---------------------------------------------------------------- c: plan view
def panel_c(ax):
    rng = np.random.default_rng(11)
    lim = 14.5

    def far(P, xy, r):
        return np.hypot(*(P[:, None, :] - xy[None]).transpose(2, 0, 1)).min(1) > r

    # old fields near the pixel (the pixel's own field + two others)
    olds = [((0.3, 0.2), 0.9), ((-6.5, 6.0), 1.2), ((7.0, -7.5), 1.4)]
    nat = rng.uniform(-lim, lim, (230, 2))
    conv = rng.uniform(-lim, lim, (34, 2))
    nat = nat[np.hypot(*nat.T) < lim]
    conv = np.vstack([conv[np.hypot(*conv.T) < lim], [[-1.8, -1.6], [2.2, -0.9]]])
    oc = np.array([c for c, _ in olds])
    rad = np.array([r for _, r in olds])
    d_old = np.hypot(*(nat[:, None, :] - oc[None]).transpose(2, 0, 1)) - rad[None]
    near_old = (d_old < OLD).any(1)
    stable = rng.random(len(nat)) < 0.35
    d_pix = np.hypot(*nat.T)
    dc_pix = np.hypot(*conv.T)
    for k, (c, r) in enumerate(olds):
        if k:     # the scored pixel's own field: buffer not drawn (it would sit on the 3 km circle)
            ax.add_patch(Circle(c, r + OLD, fc="none", ec=C_OLD, lw=0.5, ls=(0, (2, 1.5)), zorder=2))
        ax.add_patch(Circle(c, r, fc=C_OLD, ec="none", alpha=0.85, zorder=2))
    ax.add_patch(Circle((0, 0), 3.0, fc="#ECEAE4", ec=INK2, lw=0.6, zorder=1))
    ax.add_patch(Circle((0, 0), 8.0, fc="none", ec=INK, lw=0.8, zorder=1))
    ax.add_patch(Circle((0, 0), 12.0, fc="none", ec=INK2, lw=0.6, ls=(0, (4, 2)), zorder=1))
    # naturals: unstable (grey ring), near old field (hollow green), inside 3 km of pixel (crossed), used (green)
    used = stable & ~near_old & (d_pix > 3.0)
    ax.scatter(*nat[~stable].T, s=4, facecolor="none", edgecolor="#B5B2AA", lw=0.4, zorder=3)
    ax.scatter(*nat[stable & near_old].T, s=5, facecolor="white", edgecolor=CG, lw=0.6, zorder=3)
    ax.scatter(*nat[stable & ~near_old & (d_pix <= 3.0)].T, s=8, marker="x", color=CG, lw=0.6, zorder=3)
    ax.scatter(*nat[used].T, s=6, color=CG, lw=0, zorder=3)
    ax.scatter(*conv[dc_pix > 3.0].T, s=6, marker="s", color=C_CONV, lw=0, zorder=3)
    ax.scatter(*conv[dc_pix <= 3.0].T, s=8, marker="x", color=C_CONV, lw=0.6, zorder=3)
    ax.add_patch(Rectangle((-0.5, -0.5), 1, 1, fc="none", ec=INK, lw=0.6, zorder=4))
    ax.scatter(0.15, 0.1, s=30, marker="*", color=INK, lw=0, zorder=5)
    # labels
    t = dict(fontsize=5.5, color=INK, path_effects=pf.HALO, zorder=6, linespacing=1.05)
    ax.annotate(f"Scored pixel{NL}(1 km cell)", (0.0, -0.5), (0.0, -4.4), ha="center", va="top", **t,
                arrowprops=dict(arrowstyle="-", lw=0.4, color=INK2, shrinkA=0, shrinkB=1))
    ax.text(0, 2.1, "3 km", ha="center", va="center", fontsize=5.2, color=INK2, zorder=6,
            path_effects=pf.HALO)
    ax.text(5.0, 5.0, "8 km local buffer", ha="right", va="top", rotation=-45, fontsize=5.5, color=INK, zorder=6,
            path_effects=pf.HALO)
    ax.text(-8.9, -8.9, "widened, 12 km", ha="center", va="center", rotation=45, fontsize=5.5, color=INK2, zorder=6,
            path_effects=pf.HALO)
    ax.text(-6.5, 6.0 + 1.2 + OLD + 0.3, f"old field + {OLD:g} km", ha="center", va="bottom", fontsize=5.5, color=C_OLD, zorder=6,
            path_effects=pf.HALO)
    ax.set_xlim(-lim - 0.5, lim + 0.5)
    ax.set_ylim(-lim - 0.5, lim + 0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def legend_c(O, x, y):
    items = [("o_g", f"Reference (stable, > {OLD:g} km from old fields)"), ("o_h", f"Stable but < {OLD:g} km from an old field"),
             ("o_u", "Not stable"), ("s", "Converted"), ("x", "In the 3 km exclusion zone: dropped"),
             ("old", f"Old field (dotted: {OLD:g} km around it)")]
    for k, (m, lab) in enumerate(items):
        yy = y - k * 3.3
        if m == "o_g":
            O.scatter(x, yy, s=6, color=CG, lw=0)
        elif m == "o_h":
            O.scatter(x, yy, s=5, facecolor="white", edgecolor=CG, lw=0.6)
        elif m == "o_u":
            O.scatter(x, yy, s=4, facecolor="none", edgecolor="#B5B2AA", lw=0.4)
        elif m == "s":
            O.scatter(x, yy, s=6, marker="s", color=C_CONV, lw=0)
        elif m == "x":
            O.scatter(x, yy, s=8, marker="x", color=INK2, lw=0.6)
        else:
            O.scatter(x, yy, s=22, color=C_OLD, lw=0, alpha=0.85)
        O.text(x + 2.0, yy, lab, fontsize=5.5, color=INK, va="center")


def main():
    fig = plt.figure(figsize=(W * MM, H * MM))
    O = fig.add_axes([0, 0, 1, 1])
    O.set_xlim(0, W)
    O.set_ylim(0, H)
    O.axis("off")
    for x, y, s, t in ((0, 148.5, "a", "Pools, built once per bioregion and year"),
                       (0, 100.5, "b", "Steps for each old-field pixel"),
                       (110, 100.5, "c", "Plan view of the spatial rules (illustration)")):
        O.text(x, y, s, fontsize=8.5, fontweight="bold", color=INK, va="top")
        O.text(x + 4.2, y - 0.8, t, fontsize=7, color=INK, va="top")
    panel_a(O, top=140.0)
    O.plot([0, W], [103.0, 103.0], color=GRID, lw=0.6)
    panel_b(O, top=92.0)
    panel_c(axmm(fig, 108, 22, 75, 75))
    legend_c(O, 112, 19.5)
    pf.save(fig, "figS10_reference_selection")
    print("written", pf.OUT / "figS10_reference_selection.png")


if __name__ == "__main__":
    main()
