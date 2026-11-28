"""v8 condition score of abandoned pixels by GPP+height trajectory class, invaded (NIAPS) vs not, with controls.

Trajectory classes: 30_trajectory_gpp_svh.py (Mann-Kendall + Theil-Sen on annual GPP and short vegetation
height 2000-2022, the method behind trajectory_classification_30m.tif, NIAPS pixels kept). "Improving" is
class 1, both GPP and height significantly increasing. Score: FINAL deployed v8 (converted-land DoR, HCAS spline calibration, 0-1) of that year
(28_score_abandoned.py). Pixels in bioregions on deploy.SKIP are left out, as in the other reports.
Controls: v3 national sample points (natural, cropland, built-up) and abandoned-layer pixels that SANLC 2022
maps as cropland / built-up (transformed land), all scored the same way.
Boxes: median, interquartile range, whiskers at the 5th and 95th percentiles (no outliers drawn).
Also a within-bioregion contrast (invaded minus not invaded) so that bioregions with different baselines
do not mix. Output: v8/figures/trajectory_box_<year>.png, v8/results/trajectory_box_<year>.json
Run: pixi run python v8/31_trajectory_box.py 2025 2022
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

C_NO, C_YES, C_CTRL, INK, MUTED, GRID = "#2a78d6", "#eb6834", "#8a8984", "#0b0b0b", "#52514e", "#e6e5e1"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False})
CLASSES = [("Improving\n(GPP and height up)", [1]), ("Partly improving\n(GPP or height up)", [2, 3]),
           ("Stable", [4]), ("Degrading\n(GPP and/or height down)", [5, 6, 7])]


def stats(v):
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    q = np.quantile(v, [.05, .25, .5, .75, .95])
    return {"n": int(len(v)), "whislo": q[0], "q1": q[1], "med": q[2], "q3": q[3], "whishi": q[4], "fliers": []}


def run(year):
    pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts["lon"], 5), np.round(pts["lat"], 5)
    sc = pd.concat([pd.read_parquet(f) for f in glob.glob(str(lib.HERE / "results" / "v8_final" / f"{year}_*.parquet"))
                    if "tmp" not in f], ignore_index=True)
    tr = pd.read_parquet(lib.HERE / "results" / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5", "traj_class"])
    d = pts.merge(sc[["pid", "bioregion_id", "v8"]], on="pid").merge(tr, on=["lon5", "lat5"], how="left")
    d = d[~d["bioregion_id"].isin(list(deploy.SKIP)) & d["v8"].notna()]
    nat = d[d["traj_class"].notna() & d["sanlc_2022"].isin([1, 2]) & d["niaps"].isin([0, 1])]
    ctl = pd.read_parquet(lib.HERE / "results" / f"v8_final_national_{year}.parquet")
    ctl = ctl[~ctl["bioregion_id"].isin(list(deploy.SKIP)) & ctl["v8"].notna()]
    transformed = d[d["sanlc_2022"].isin([4, 5])]

    boxes, res = [], {"year": year, "n_natural_with_class": int(len(nat)), "classes": {}}
    pos, labels, colors = [], [], []
    x = 0.0
    for name, codes in CLASSES:
        g = nat[nat["traj_class"].isin(codes)]
        r = {}
        for j, (inv, lab, col) in enumerate([(0, "not invaded", C_NO), (1, "invaded", C_YES)]):
            v = g.loc[g["niaps"] == inv, "v8"]
            r[lab] = stats(v)
            boxes.append(r[lab])
            pos.append(x + j * 0.8)
            colors.append(col)
        # within-bioregion contrast: median(invaded) - median(not invaded), bioregions with >= 30 of each
        m = g.groupby(["bioregion_id", "niaps"])["v8"].agg(["median", "size"]).unstack("niaps")
        ok = (m[("size", 0)] >= 30) & (m[("size", 1)] >= 30)
        dif = (m[("median", 1)] - m[("median", 0)])[ok]
        r["within_bioregion_invaded_minus_not"] = {
            "n_bioregions": int(ok.sum()), "median": float(dif.median()) if len(dif) else None,
            "min": float(dif.min()) if len(dif) else None, "max": float(dif.max()) if len(dif) else None,
            "n_negative": int((dif < 0).sum())}
        res["classes"][name.replace("\n", " ")] = r
        labels.append((x + 0.4, f"{name}\nn = {r['not invaded']['n']:,} | {r['invaded']['n']:,}"))
        x += 2.2
    x += 0.4
    ctrl = [("Natural\n(sample)", ctl.loc[ctl["role"] == "good", "v8"]),
            ("Cropland\n(sample)", ctl.loc[(ctl["role"] == "bad") & ctl["cultivated_test"].astype(bool), "v8"]),
            ("Built-up\n(sample)", ctl.loc[(ctl["role"] == "bad") & ~ctl["cultivated_test"].astype(bool), "v8"]),
            ("Abandoned layer,\nnow cropland", transformed.loc[transformed["sanlc_2022"] == 5, "v8"]),
            ("Abandoned layer,\nnow built-up", transformed.loc[transformed["sanlc_2022"] == 4, "v8"])]
    res["controls"] = {}
    for name, v in ctrl:
        s = stats(v)
        res["controls"][name.replace("\n", " ")] = s
        boxes.append(s)
        pos.append(x)
        colors.append(C_CTRL)
        labels.append((x, f"{name}\nn = {s['n']:,}"))
        x += 1.3

    fig, ax = plt.subplots(figsize=(15, 5.2))
    bp = ax.bxp(boxes, positions=pos, widths=0.7, patch_artist=True, showfliers=False,
                medianprops={"color": INK, "linewidth": 1.4}, whiskerprops={"color": MUTED}, capprops={"color": MUTED})
    for b, c in zip(bp["boxes"], colors):
        b.set_facecolor(c)
        b.set_edgecolor(MUTED)
    ax.set_xticks([p for p, _ in labels], [t for _, t in labels], fontsize=8)
    ax.set_ylabel(f"v8 condition (final, 0-1), {year}")
    ax.yaxis.grid(True, color=GRID)
    ax.set_axisbelow(True)
    ax.axvline(pos[7] + 0.9, color=GRID, linewidth=1.5)
    ax.legend([plt.Rectangle((0, 0), 1, 1, fc=c) for c in (C_NO, C_YES, C_CTRL)],
              ["Abandoned, not invaded", "Abandoned, NIAPS-invaded", "Controls"], frameon=False, loc="upper left",
              ncol=3)
    imp = res["classes"]["Improving (GPP and height up)"]["within_bioregion_invaded_minus_not"]
    ax.set_title(f"Condition score by GPP+height trajectory class, invaded vs not, with controls ({year}). "
                 f"Improving class: within-bioregion median shift for invaded {imp['median']:+.3f}", loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(lib.HERE / "figures" / f"trajectory_box_{year}.png", dpi=150)
    plt.close(fig)
    (lib.HERE / "results" / f"trajectory_box_{year}.json").write_text(json.dumps(res, indent=1, default=float))
    print(year, {k: {g: (v["med"] if isinstance(v, dict) and "med" in v else None) for g, v in r.items()}
                 for k, r in res["classes"].items()})
    print("  within-bioregion invaded - not:", {k: r["within_bioregion_invaded_minus_not"] for k, r in res["classes"].items()})


for y in sys.argv[1:]:
    run(int(y))
