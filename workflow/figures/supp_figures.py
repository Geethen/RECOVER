"""Supplementary figures: calibration, persistence, invaded contrast pool, reference sample, local coverage.

Same style as figures/main_figures.py.
  figS1_calibration     raw DoR -> 0..1 (monotone spline), 2022, bioregion and local scores
  figS2_persistence     2022 -> 2025: share of each group's near-natural / severely degraded pixels keeping their
                        class, vs untransformed land
  figS3_niaps_term      invaded contrast pool: class shares of positive-trend land and invaded candidates with /
                        without it, 2022
  figS4_sample          reference sample: national points by role
  figS5_local_coverage  local-ring coverage: share of abandoned pixels with a local score per 10 km cell,
                        and ring radius

Inputs: results/oldfield_scores_calibration_2022.json, results/trend_condition_transitions.json,
        results/headline_numbers.json, results/oldfield_scores/, data/points/national_points_v3.parquet,
        data/extracted/aef/abandoned/points.parquet
Outputs: results/figures/figS1_calibration ... figS5_local_coverage (.pdf, .png)
Run: pixi run python workflow/figures/supp_figures.py
"""
import glob
import json

import numpy as np
import pandas as pd

import paths
import scorer
import spline
import shared

pf = paths.load_script("figures/main_figures.py", "pf")
plt, MM, INK, INK2, MUTED, GRID = pf.plt, pf.MM, pf.INK, pf.INK2, pf.MUTED, pf.GRID
R = paths.RESULTS
GROUPS = ["both up", "GPP only", "height only", "invaded candidate", "stable", "degrading"]


def s1():
    fig, axs = plt.subplots(1, 2, figsize=(120 * MM, 55 * MM), sharey=True)
    # 2022 only, both scopes, from the knots of the deployed old-field scoring
    k = json.loads((R / "oldfield_scores_calibration_2022.json").read_text())
    for ax, key, lab in zip(axs, ("x_values_bio", "x_values"), ("Bioregion-wide references", "Local references")):
        xv = k[key]
        x = np.linspace(xv[0] - 0.02, xv[-1] + 0.02, 300)
        ax.plot(x, spline.calibrate(x, xv, k["y_values"]), color=INK, lw=1)
        ax.scatter(xv, k["y_values"], s=10, color=INK, zorder=3)
        for xx, yy, t in zip(xv, k["y_values"], ("0.1st pct", "median converted", "median reference", "99.9th pct")):
            ax.annotate(t, (xx, yy), xytext=(4, -8 if yy > 0.5 else 4), textcoords="offset points", fontsize=5.5,
                        color=INK2)
        ax.set_xlabel("Degree of regeneration (DoR, raw)")
        ax.text(0, 1.02, lab, transform=ax.transAxes, fontsize=7)
        ax.yaxis.grid(True, color=GRID, lw=0.4)
    axs[0].set_ylabel("Rescaled DoR (0-1)")
    pf.letter(axs[0], "a", -0.18, 1.02)
    pf.letter(axs[1], "b", -0.05, 1.02)
    fig.tight_layout()
    pf.save(fig, "figS1_calibration")


def s2():
    t = json.loads((R / "trend_condition_transitions.json").read_text())
    fig, axs = plt.subplots(1, 2, figsize=(150 * MM, 55 * MM), sharey=True)
    for ax, sc, lab in zip(axs, ("bio", "loc"), ("Bioregion score", "Local score")):
        y = np.arange(len(GROUPS))[::-1]
        for cls, col, off in (("good", pf.C_GOOD, 0.12), ("poor", pf.C_POOR, -0.12)):
            v = [t["abandoned"][sc][g].get(cls, {}).get(cls, np.nan) for g in GROUPS]
            ax.scatter(v, y + off, s=14, color=col, zorder=3, label=f"{'Near-natural' if cls == 'good' else 'Severely degraded'} in 2022, same in 2025")
            null = t["national_naturals_null"][sc]["crosstab"].get(cls, {}).get(cls, np.nan)
            ax.axvline(null, color=col, lw=0.6, ls=(0, (2, 2)))
        ax.set_yticks(y, [pf.LABEL[g] for g in GROUPS])
        ax.set_xlim(0.4, 1)
        ax.set_xlabel("Share keeping its 2022 class in 2025")
        ax.text(0, 1.02, lab, transform=ax.transAxes, fontsize=7)
        ax.xaxis.grid(True, color=GRID, lw=0.4)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axs[1].legend(loc="lower left", fontsize=5.5, handletextpad=0.2)
    axs[1].text(0.99, -0.3, "Dashed: untransformed land (national sample)", transform=axs[1].transAxes, ha="right",
                fontsize=5.5, color=INK2)
    pf.letter(axs[0], "a", -0.55, 1.02)
    pf.letter(axs[1], "b", -0.05, 1.02)
    fig.tight_layout()
    pf.save(fig, "figS2_persistence")


def s3():
    """Reported scope (scorer.REPORT_SCOPE: bioregion; DOR_REPORT_SCOPE=hyb gives the hybrid "local else bioregion"),
    2022; class shares of positive-trend land and invaded candidates with and without the invaded contrast pool
    (thresholds refitted)."""
    h = json.loads((R / "headline_numbers.json").read_text())[scorer.REPORT_SCOPE]
    rows = [("Positive-trend land", h["groups_2022"]["positive-trend land"], "With invaded pool (main analysis)"),
            ("", h["no_niaps_2022"]["positive-trend land"], "Without invaded pool"),
            ("Invaded candidates", h["groups_2022"]["invaded candidate"], "With invaded pool (main analysis)"),
            ("", h["no_niaps_2022"]["invaded candidate"], "Without invaded pool")]
    cols = (("good", pf.C_GOOD, "Near-natural"), ("indistinguishable", pf.C_IND, "Indeterminate"),
            ("poor", pf.C_POOR, "Severely degraded"))
    fig, ax = plt.subplots(figsize=(120 * MM, 48 * MM))
    ys = [3.3, 2.5, 1.0, 0.2]
    for y, (grp, sh, run) in zip(ys, rows):
        x0 = 0.0
        for k, c, lab in cols:
            v = sh[k]
            ax.barh(y, v, left=x0, height=0.62, color=c, label=lab if y == ys[0] else None)
            ax.text(x0 + v / 2, y, f"{v * 100:.0f}%", ha="center", va="center", fontsize=6, color=pf.text_on(c))
            x0 += v
        ax.text(-0.02, y, run, ha="right", va="center", fontsize=6, color=INK2)
        if grp:
            ax.text(-0.02, y + 0.52, grp, ha="right", va="bottom", fontsize=6.5, color=INK, fontweight="bold")
    ax.set_xlim(0, 1)
    ax.set_ylim(-0.4, 4.2)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1], ["0%", "50%", "100%"])
    ax.tick_params(labelsize=6)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, 1.13), ncol=3, fontsize=6, frameon=False, handlelength=1.2)
    fig.subplots_adjust(left=0.36, right=0.96, bottom=0.12, top=0.86)
    pf.save(fig, "figS3_niaps_term")


def s4(base):
    land, B, ext = base
    N = pd.read_parquet(paths.POINTS / "national_points_v3.parquet", columns=["role", "x", "y"])
    fig = plt.figure(figsize=(120 * MM, 100 * MM))
    ax = fig.add_axes([0, 0, 1, 1])
    pf.draw_base(ax, land, B, ext)
    for role, col, lab in (("good", "#1baf7a", "Untransformed"), ("bad", "#eb6834", "Cropland / built-up"),
                           ("unlabelled", "#6250d6", "Abandoned")):
        d = N[N.role == role]
        ax.scatter(d.x, d.y, s=0.05, color=col, lw=0, rasterized=True, zorder=2, label=f"{lab} (n = {len(d):,})")
    ax.legend(loc="upper left", fontsize=6, markerscale=40, bbox_to_anchor=(0.0, 0.85))
    pf.save(fig, "figS4_sample")


def s5(base):
    land, B, ext = base
    files = [f for f in glob.glob(str(R / "oldfield_scores" / "2022_*.parquet")) if "tmp" not in f]
    d = pd.concat([pd.read_parquet(f, columns=["pid", "r_km", "reported"]) for f in files])
    xy = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet",
                         columns=["pid", "x", "y"])
    d = d.merge(xy, on="pid")
    fig = plt.figure(figsize=(183 * MM, 80 * MM))
    ax = fig.add_axes([0.0, 0.02, 0.58, 0.95])
    pf.draw_base(ax, land, B, ext)
    a = pf.grid(d.x.to_numpy(), d.y.to_numpy(), d.r_km.notna().astype(float).to_numpy(), ext, how="mean")
    im = ax.imshow(a, extent=ext, cmap=pf.BLUES, vmin=0, vmax=1, interpolation="nearest", zorder=2)
    pf.mapcbar(fig, ax, im, "Share of abandoned pixels with a local score", ticks=[0, 0.5, 1])
    pf.letter(ax, "a", 0.04, 0.95)
    ax2 = fig.add_axes([0.70, 0.2, 0.27, 0.65])
    r = d.r_km.dropna()
    steps = sorted(r.unique())
    share = [(r == s).mean() for s in steps]
    ax2.bar(range(len(steps)), share, color=pf.C_GOOD, width=0.7)
    ax2.set_xticks(range(len(steps)), [f"{s:.0f}" for s in steps])
    ax2.set_xlabel("Outer ring radius (km)")
    ax2.set_ylabel("Share of locally scored pixels")
    ax2.yaxis.grid(True, color=GRID, lw=0.4)
    ax2.set_axisbelow(True)
    ax2.text(0.02, 0.98, f"{d.r_km.notna().mean():.0%} of abandoned pixels\nhave a local score",
             transform=ax2.transAxes, ha="left", va="top", fontsize=6, color=INK2)
    pf.letter(ax2, "b", -0.2, 1.0)
    pf.save(fig, "figS5_local_coverage")


def main():
    base = pf.basemap()
    s1()
    s2()
    s3()
    s4(base)
    s5(base)
    print("supplementary figures in", pf.OUT)


if __name__ == "__main__":
    main()
