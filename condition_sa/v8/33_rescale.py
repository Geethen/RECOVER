"""Two ways to put the converted-land v8 score (conv DoR) on a 0 (transformed) .. 1 (natural) scale.

  A  anchored     per bioregion: (conv - median conv of its cropland points) / (median conv of its stable
                  naturals - median conv of its cropland points). 0 = typical cropland, 1 = typical stable
                  natural (the good pool); values outside [0, 1] are kept. Linear: within a bioregion it only
                  shifts and stretches.
  B  calibrated   per bioregion logistic fit of natural (all naturals) vs converted (cropland + built-up)
                  on logit(conv) = log(m_conv / m_good), class-balanced: P = 1 / (1 + exp(-(a + b * logit(conv)))).
                  This is the k-NN density-ratio form 1 / (1 + c (m_good / m_conv)^b) with the steepness b
                  and offset c fitted instead of set to the intrinsic dimension. Probability-like.
  C  HCAS spline  ClassicHCAS calibrate(): monotone Hermite spline (R splinefun "monoH.FC", hcas_calib.py)
                  through knots x = (0.1st percentile, median of highly modified = cropland + built-up,
                  median of reference = stable naturals, 99.9th percentile) of the bioregion's conv scores, with
                  ClassicHCAS's default y = (0, 0.101, 0.944, 1); clipped to [0, 1]. C_nat: one national curve
                  from the same knots over all reported bioregions (as HCAS calibrates one map).
All are monotone within a bioregion, so a bioregion's own ranking (and its AUCs) is unchanged; they
differ in how bioregions line up with each other and in how the middle of the scale is used.
Sample points are scored out of fold for B (5 folds of 10 km blocks); A's anchors are medians and are
taken from all points (the anchors themselves are the only thing fitted).
Evaluated on: the national sample points, every abandoned pixel (trajectory class x NIAPS, 30_/31_), and
the thicket expert test points (Albany Thicket parameters). Years 2025 and 2022.
Output: v8/results/rescale_<year>.json, v8/figures/rescale_<year>.png
Run: pixi run python v8/33_rescale.py 2025 2022
"""
import glob
import json
import sys

import matplotlib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

import deploy
import hcas_calib
import lib

matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402

EPS = 1e-6
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})


def logit(p):
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def fit_b(x, y):
    m = LogisticRegression(class_weight="balanced", C=1e6, max_iter=1000).fit(x.reshape(-1, 1), y)
    return float(m.intercept_[0]), float(m.coef_[0, 0])


def apply_b(x, ab):
    return 1 / (1 + np.exp(-(ab[0] + ab[1] * x)))


def run(year):
    N = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "iav", "block"])
    C = pd.read_parquet(lib.HERE / "results" / f"national_scored_{year}.parquet").merge(N, on="pid")
    C = C[~C["bioregion_id"].isin(list(deploy.SKIP)) & C["dor_conv"].notna()].reset_index(drop=True)
    C["grp"] = np.where(C.role == "good", "natural", np.where(C.role == "unlabelled", "abandoned",
                        np.where(C.cultivated_test.astype(bool), "cropland", "built-up")))
    C["x"] = logit(C["dor_conv"])
    C["A"], C["B"], C["C"] = np.nan, np.nan, np.nan

    def knots(d, stable):
        return [d["dor_conv"].quantile(0.001), d.loc[d.grp.isin(["cropland", "built-up"]), "dor_conv"].median(),
                d.loc[stable, "dor_conv"].median(), d["dor_conv"].quantile(0.999)]
    stable_all = pd.Series(False, index=C.index)
    par = {}
    for b, d in C.groupby("bioregion_id"):
        crop = d.grp == "cropland"
        stable = (d.grp == "natural") & (d.iav <= np.nanquantile(d.loc[crop, "iav"], deploy.CUT))
        lo, hi = d.loc[crop, "dor_conv"].median(), d.loc[stable, "dor_conv"].median()
        C.loc[d.index, "A"] = (d["dor_conv"] - lo) / (hi - lo)
        kn = knots(d, stable)
        C.loc[d.index, "C"] = hcas_calib.calibrate(d["dor_conv"].to_numpy(), kn)
        stable_all[d.index[stable]] = True
        lab = d.grp.isin(["natural", "cropland", "built-up"])
        y = (d.grp == "natural").to_numpy()
        ab = fit_b(d.loc[lab, "x"].to_numpy(), y[lab.to_numpy()])
        # out of fold for the sample points: 5 folds of 10 km blocks
        blk = pd.factorize(d["block"])[0] % 5
        oof = np.full(len(d), np.nan)
        for f in range(5):
            tr = lab.to_numpy() & (blk != f)
            if y[tr].all() or not y[tr].any():
                continue
            oof[blk == f] = apply_b(d["x"].to_numpy()[blk == f], fit_b(d["x"].to_numpy()[tr], y[tr]))
        C.loc[d.index, "B"] = oof
        par[int(b)] = {"A_lo": lo, "A_hi": hi, "B_a": ab[0], "B_b": ab[1], "C_knots": kn, "n_crop": int(crop.sum()),
                       "n_stable": int(stable.sum())}
    KN_NAT = knots(C, stable_all.to_numpy())
    C["C_nat"] = hcas_calib.calibrate(C["dor_conv"].to_numpy(), KN_NAT)
    res = {"year": year, "params": par, "C_nat_knots": KN_NAT, "sample": {}}
    for s in ("dor", "dor_conv", "A", "B", "C", "C_nat"):
        r = {"median": C.groupby("grp")[s].median().round(3).to_dict(),
             "iqr": (C.groupby("grp")[s].quantile(.75) - C.groupby("grp")[s].quantile(.25)).round(3).to_dict()}
        for a, bb in (("natural", "cropland"), ("natural", "built-up"), ("abandoned", "cropland")):
            z = C[C.grp.isin([a, bb])].dropna(subset=[s])
            r[f"pooled_auc_{a}_vs_{bb}"] = round(float(roc_auc_score(z.grp == a, z[s])), 4)
        res["sample"][s] = r

    # abandoned pixels
    pts = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                          columns=["pid", "lon", "lat", "niaps", "sanlc_2022"])
    pts["lon5"], pts["lat5"] = np.round(pts["lon"], 5), np.round(pts["lat"], 5)
    sc = pd.concat([pd.read_parquet(f, columns=["pid", "bioregion_id", "dor_conv"])
                    for f in glob.glob(str(lib.HERE / "results" / "abandoned" / f"{year}_*.parquet")) if "tmp" not in f])
    tr = pd.read_parquet(lib.HERE / "results" / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5", "traj_class"])
    P = pts.merge(sc, on="pid").merge(tr, on=["lon5", "lat5"], how="left")
    P = P[P.bioregion_id.isin(list(par)) & P.dor_conv.notna()].reset_index(drop=True)
    lo = P.bioregion_id.map({b: v["A_lo"] for b, v in par.items()})
    hi = P.bioregion_id.map({b: v["A_hi"] for b, v in par.items()})
    P["A"] = (P.dor_conv - lo) / (hi - lo)
    P["B"] = 1 / (1 + np.exp(-(P.bioregion_id.map({b: v["B_a"] for b, v in par.items()})
                              + P.bioregion_id.map({b: v["B_b"] for b, v in par.items()}) * logit(P.dor_conv))))
    P["C"] = np.nan
    for b, d in P.groupby("bioregion_id"):
        P.loc[d.index, "C"] = hcas_calib.calibrate(d.dor_conv.to_numpy(), par[int(b)]["C_knots"])
    P["C_nat"] = hcas_calib.calibrate(P.dor_conv.to_numpy(), KN_NAT)
    nat = P[P.sanlc_2022.isin([1, 2]) & P.niaps.isin([0, 1]) & P.traj_class.notna()].copy()
    nat["cls"] = nat.traj_class.map({1: "improving", 2: "partly improving", 3: "partly improving", 4: "stable",
                                     5: "degrading", 6: "degrading", 7: "degrading"})
    res["abandoned"] = {}
    for s in ("A", "B", "C", "C_nat"):
        g = nat.groupby(["cls", "niaps"])[s].median().unstack().round(3)
        res["abandoned"][s] = {"median_by_class_niaps": {c: {("invaded" if k == 1 else "not invaded"): v
                                                             for k, v in row.items()} for c, row in g.iterrows()},
                               "share_in_0.1_0.9": round(float(nat[s].between(0.1, 0.9).mean()), 3),
                               "share_below_0": round(float((nat[s] < 0).mean()), 3),
                               "share_above_1": round(float((nat[s] > 1).mean()), 3),
                               "median_all": round(float(nat[s].median()), 3),
                               "now_cropland": round(float(P.loc[P.sanlc_2022 == 5, s].median()), 3),
                               "now_built": round(float(P.loc[P.sanlc_2022 == 4, s].median()), 3)}
    # expert thicket test points (Albany Thicket parameters)
    E = pd.read_parquet(lib.HERE / "results" / "expert_years_scores.parquet")
    E = E[(E.set == "test") & (E.year == year)].copy()
    p20 = par.get(20)
    res["expert"] = {}
    if p20:
        E["A"] = (E.dor_conv - p20["A_lo"]) / (p20["A_hi"] - p20["A_lo"])
        E["B"] = apply_b(logit(E.dor_conv), (p20["B_a"], p20["B_b"]))
        E["C"] = hcas_calib.calibrate(E.dor_conv.to_numpy(), p20["C_knots"])
        E["C_nat"] = hcas_calib.calibrate(E.dor_conv.to_numpy(), KN_NAT)
        for s in ("A", "B", "C", "C_nat"):
            res["expert"][s] = E.groupby("consensus")[s].median().round(3).to_dict()
    (lib.HERE / "results" / f"rescale_{year}.json").write_text(json.dumps(res, indent=1, default=float))

    # figure: rows = A, B; columns = sample categories, abandoned trajectory x NIAPS, expert classes, histogram
    fig, ax = plt.subplots(4, 4, figsize=(16, 15), gridspec_kw={"width_ratios": [1, 2.2, 1.1, 1]}, layout="constrained")
    cat = {"natural": "#1baf7a", "abandoned": "#2a78d6", "built-up": "#8a8984", "cropland": "#eb6834"}
    for i, (s, title) in enumerate((("A", "A  anchored\n0 = median cropland, 1 = median stable natural"),
                                    ("B", "B  calibrated\nprobability of natural"),
                                    ("C", "C  HCAS spline\nper bioregion"),
                                    ("C_nat", "C_nat  HCAS spline\none national curve"))):
        a = ax[i, 0]
        bp = a.boxplot([C.loc[C.grp == g, s].dropna() for g in cat], patch_artist=True, showfliers=False,
                       whis=(5, 95), widths=0.6, medianprops={"color": "#0b0b0b"})
        for p, c in zip(bp["boxes"], cat.values()):
            p.set_facecolor(c)
        a.set_xticks(range(1, 5), list(cat), rotation=20)
        a.set_ylabel(title, fontsize=9, fontweight="bold")
        a.set_title("National sample points" + (" (B out of fold)" if s == "B" else ""), loc="left")
        a = ax[i, 1]
        data, pos, col, ticks = [], [], [], []
        for k, c in enumerate(["improving", "partly improving", "stable", "degrading"]):
            for j, inv in enumerate((0, 1)):
                data.append(nat.loc[(nat.cls == c) & (nat.niaps == inv), s].dropna())
                pos.append(k * 2.4 + j * 0.9)
                col.append(["#2a78d6", "#eb6834"][j])
            ticks.append((k * 2.4 + 0.45, c.replace(" ", "\n")))
        for k, (nm, code) in enumerate((("now\ncropland", 5), ("now\nbuilt-up", 4))):
            data.append(P.loc[P.sanlc_2022 == code, s].dropna())
            pos.append(4 * 2.4 + 0.3 + k * 1.2)
            col.append("#8a8984")
            ticks.append((pos[-1], nm))
        bp = a.boxplot(data, positions=pos, patch_artist=True, showfliers=False, whis=(5, 95), widths=0.7,
                       medianprops={"color": "#0b0b0b"})
        for p, c in zip(bp["boxes"], col):
            p.set_facecolor(c)
        a.set_xticks([t for t, _ in ticks], [n for _, n in ticks])
        a.set_title("Abandoned pixels by GPP+height trajectory\n(blue not invaded, orange NIAPS-invaded; grey controls)", loc="left")
        a = ax[i, 2]
        if p20:
            cl = ["intact", "moderate", "severe", "transformed"]
            bp = a.boxplot([E.loc[E.consensus == c, s].dropna() for c in cl], patch_artist=True, showfliers=False,
                           whis=(5, 95), widths=0.6, medianprops={"color": "#0b0b0b"})
            for p in bp["boxes"]:
                p.set_facecolor("#9db4d6")
            a.set_xticks(range(1, 5), cl, rotation=20)
            a.set_title("Thicket expert\ntest points", loc="left")
        a = ax[i, 3]
        a.hist(nat[s].clip(-0.5, 1.5), bins=80, color="#2a78d6")
        a.set_title(f"All abandoned pixels\n{res['abandoned'][s]['share_in_0.1_0.9']:.0%} between 0.1 and 0.9", loc="left")
        a.set_yticks([])
        for a in ax[i]:
            a.grid(axis="y", color="#e6e5e1")
            a.set_axisbelow(True)
    fig.suptitle(f"Converted-land v8 score on a 0-1 scale: A, B and the HCAS calibration (C, C_nat) ({year})", fontsize=11)
    fig.savefig(lib.HERE / "figures" / f"rescale_{year}.png", dpi=140)
    plt.close(fig)
    print(json.dumps({k: v for k, v in res.items() if k != "params"}, indent=1, default=float))


for yr in sys.argv[1:]:
    run(int(yr))
