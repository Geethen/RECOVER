"""Summaries and figures of the FINAL deployed v8 score (37_v8_final.py: converted-land DoR, HCAS spline 0-1) over every abandoned pixel (28_score_abandoned.py).

Groups
  abandoned   pixels of the secondary-natural layer that SANLC 2022 still maps as natural (1) or
              secondary natural (2); split by NIAPS at the pixel (`niaps` == 1 invaded, 0 not)
  controls    (a) abandoned-layer pixels that SANLC 2022 maps as transformed again: cropland (5),
              built-up (4), mine (6), plantation (7), artificial water (3);
              (b) the v3 national sample points scored the same way: natural, cropland, built-up
Bioregions on deploy.SKIP and bioregions without a model are left out of every group.
Bars of increasing median vegetation height (GPW short vegetation height v1, stored in 0.1 m; converted to m)
and uGPP (GPW uncalibrated GPP v1, gC m-2 yr-1), both 2022:
deciles over the abandoned pixels, median score per decile with the interquartile range, for invaded
and not-invaded pixels; and the same within bioregion (decile of the pixel's own bioregion), which
removes the between-bioregion gradient that GPP and height share with the pools.
Output: v8/results/abandoned_summary_<year>.json, v8/figures/abandoned_<year>_*.png
Run: pixi run python v8/29_abandoned_report.py 2025
"""
import glob
import json
import sys

import matplotlib
import numpy as np
import pandas as pd

import deploy
import lib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

YEAR = int(sys.argv[1])
FIG = lib.HERE / "figures"
FIG.mkdir(exist_ok=True)
C_NO, C_YES, C_CTRL = "#2a78d6", "#eb6834", "#8a8984"
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})

pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                      columns=["pid", "gpp_2022", "svh_2022", "sanlc_2022", "niaps", "niaps_frac3"])
pts["height_m"] = pts["svh_2022"] * 0.1          # GEE catalog: band `height`, scale 0.1 -> metres
sc = pd.concat([pd.read_parquet(f) for f in glob.glob(str(lib.HERE / "results" / "v8_final" / f"{YEAR}_*.parquet"))
                if not f.endswith(".tmp.parquet")], ignore_index=True)
px = sc.merge(pts, on="pid", how="left")
n_all = len(px)
skip = px["bioregion_id"].isin(list(deploy.SKIP))
px = px[~skip & px["v8"].notna()].copy()
ctl = pd.read_parquet(lib.HERE / "results" / f"v8_final_national_{YEAR}.parquet")
ctl = ctl[~ctl["bioregion_id"].isin(list(deploy.SKIP)) & ctl["v8"].notna()]

ab = px[px["sanlc_2022"].isin([1, 2])].copy()
ab["inv"] = np.where(ab["niaps"] == 1, "invaded", np.where(ab["niaps"] == 0, "not invaded", None))
ab = ab[ab["inv"].notna()]


def q(s):
    s = s.dropna()
    return {"n": int(len(s)), "median": float(s.median()), "q25": float(s.quantile(.25)), "q75": float(s.quantile(.75)),
            "mean": float(s.mean())}


summary = {"year": YEAR, "pixels_extracted": int(n_all), "pixels_scored_reported": int(len(px)),
           "pixels_in_skipped_bioregions": int(skip.sum()),
           "abandoned_natural": {g: q(d["v8"]) for g, d in ab.groupby("inv")},
           "abandoned_all": q(ab["v8"]),
           "controls_abandoned_layer_retransformed": {
               name: q(px.loc[px["sanlc_2022"] == c, "v8"])
               for c, name in [(5, "cropland"), (4, "built-up"), (6, "mine"), (7, "plantation"), (3, "water")]},
           "controls_national_sample": {
               "natural": q(ctl.loc[ctl["role"] == "good", "v8"]),
               "cropland": q(ctl.loc[(ctl["role"] == "bad") & ctl["cultivated_test"].astype(bool), "v8"]),
               "built-up": q(ctl.loc[(ctl["role"] == "bad") & ~ctl["cultivated_test"].astype(bool), "v8"]),
               "abandoned (sample points)": q(ctl.loc[ctl["role"] == "unlabelled", "v8"])}}


def bins(v, k=10):
    e = np.unique(np.nanquantile(v, np.linspace(0, 1, k + 1)))
    return pd.cut(v, e, include_lowest=True, duplicates="drop"), e


def bar_panel(ax, d, col, label, within):
    if within:
        r = d.groupby("bioregion_id")[col].rank(pct=True)
        d = d.assign(b=pd.cut(r, np.linspace(0, 1, 11), include_lowest=True, labels=range(1, 11)))
        ticks = [f"{i}" for i in range(1, 11)]
    else:
        d = d.assign(b=bins(d[col].to_numpy())[0])
        fmt = ".1f" if col == "height_m" else ".0f"
        ticks = [f"{iv.left:{fmt}}-{iv.right:{fmt}}" for iv in d["b"].cat.categories]
    g = d.groupby(["b", "inv"], observed=False)["v8"]
    med, lo, hi, cnt = g.median().unstack(), g.quantile(.25).unstack(), g.quantile(.75).unstack(), g.size().unstack()
    x = np.arange(len(med))
    w = 0.38
    out = {}
    for j, (grp, c) in enumerate([("not invaded", C_NO), ("invaded", C_YES)]):
        if grp not in med:
            continue
        m = med[grp].where(cnt[grp] >= 30)
        xx = x + (j - 0.5) * (w + 0.02)
        ax.bar(xx, m, width=w, color=c, label=grp, zorder=2)
        ax.errorbar(xx, m, yerr=[m - lo[grp].where(cnt[grp] >= 30), hi[grp].where(cnt[grp] >= 30) - m],
                    fmt="none", ecolor=MUTED, elinewidth=0.8, capsize=0, zorder=3)
        out[grp] = {"median": m.round(4).tolist(), "n": cnt[grp].fillna(0).astype(int).tolist()}
    ax.set_xticks(x, ticks, rotation=45 if not within else 0, ha="right" if not within else "center")
    ax.set_xlabel(label + (" (decile within bioregion)" if within else " (national deciles)"))
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    return out


def control_panel(ax):
    items = [("Abandoned, not invaded", ab.loc[ab.inv == "not invaded", "v8"], C_NO),
             ("Abandoned, invaded", ab.loc[ab.inv == "invaded", "v8"], C_YES),
             ("Natural (sample)", ctl.loc[ctl.role == "good", "v8"], C_CTRL),
             ("Cropland (sample)", ctl.loc[(ctl.role == "bad") & ctl.cultivated_test.astype(bool), "v8"], C_CTRL),
             ("Built-up (sample)", ctl.loc[(ctl.role == "bad") & ~ctl.cultivated_test.astype(bool), "v8"], C_CTRL)]
    for c, name in [(5, "cropland"), (4, "built-up"), (6, "mine"), (7, "plantation")]:
        items.append((f"Abandoned layer, now {name}", px.loc[px.sanlc_2022 == c, "v8"], C_CTRL))
    items = [(n, s.dropna(), c) for n, s, c in items if s.notna().sum() >= 30]
    y = np.arange(len(items))[::-1]
    for yy, (n, s, c) in zip(y, items):
        med = s.median()
        ax.barh(yy, med, height=0.6, color=c, zorder=2)
        ax.errorbar(med, yy, xerr=[[med - s.quantile(.25)], [s.quantile(.75) - med]], fmt="none", ecolor=MUTED,
                    elinewidth=0.8, zorder=3)
        ax.text(s.quantile(.75) + 0.005, yy, f"{med:.3f}  (n={len(s):,})", va="center", fontsize=8, color=MUTED)
    ax.set_yticks(y, [n for n, _, _ in items])
    ax.set_xlabel(f"v8 condition (final, 0-1), {YEAR}: median and IQR")
    lo = min(s.quantile(.25) for _, s, _ in items)
    ax.set_xlim(max(0, lo - 0.05), 0.75)
    ax.xaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)


for within in (False, True):
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    summary[f"svh_bars{'_within' if within else ''}"] = bar_panel(ax[0], ab, "height_m", "Median vegetation height 2022 (m)", within)
    summary[f"gpp_bars{'_within' if within else ''}"] = bar_panel(ax[1], ab, "gpp_2022", "uGPP 2022 (gC m$^{-2}$ yr$^{-1}$)", within)
    ax[0].set_ylabel(f"v8 condition (final, 0-1), {YEAR}\nmedian, bars = IQR")
    lo = np.nanmin([ab["v8"].quantile(.05)])
    for a in ax:
        a.set_ylim(max(0, lo - 0.02), None)
    ax[1].legend(frameon=False, loc="upper left")
    fig.suptitle(f"Abandoned pixels still natural in SANLC 2022: condition score by height and GPP, "
                 f"with and without NIAPS invasives ({len(ab):,} px)")
    fig.tight_layout()
    fig.savefig(FIG / f"abandoned_{YEAR}_height_gpp{'_within_bioregion' if within else ''}.png", dpi=150)
    plt.close(fig)

fig, ax = plt.subplots(figsize=(9, 4.6))
control_panel(ax)
ax.set_title(f"Abandoned pixels vs controls (transformed land), {YEAR}", loc="left")
fig.tight_layout()
fig.savefig(FIG / f"abandoned_{YEAR}_controls.png", dpi=150)
(lib.HERE / "results" / f"abandoned_summary_{YEAR}.json").write_text(json.dumps(summary, indent=1, default=float))
print(json.dumps({k: v for k, v in summary.items() if not k.endswith("bars") and "bars" not in k}, indent=1, default=float))
