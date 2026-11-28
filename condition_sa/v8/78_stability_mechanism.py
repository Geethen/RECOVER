"""Why does the stability rule help? (user, 2026-11-10)

Hypothesis: year-to-year variability of the embedding is itself a condition signal. Degraded untransformed land
(e.g. thicket that has lost its evergreen woody cover) varies more between years. Unstable untransformed points
in the reference pool are then close matches for degraded land, which raises the DoR of degraded land and
compresses the condition gradient. The stability rule removes those matches.

Checks (bioregion 20 = the thicket field calibration plots, 2022; reference pool rules as deployed + the new
rule that mapped invaded points (niaps_frac3 > 0) are never references; buffer 4 km; k 17; 3 km exclusion):
  1. plot variability by condition class; M (Hand & Till) of variability alone (lower = better condition)
  2. share of plots of each class whose own variability passes the stability cut at several cut values
  3. neighbour composition: with NO stability rule, the share of each plot's 17 most similar reference points
     that would fail the 0.05 cut, and their mean variability, by class
  4. M of m_ref and of the converted-term DoR with (a) stable pool (cut 0.05), (b) all untransformed (no rule),
     (c) a random subsample of (b) of the same size as (a) (pool size control), (d) the unstable points only
  5. nationally (31 bioregions): median variability of old-field sample points, untransformed points, stable
     references and cropland; and the share of old fields' 17 most similar references (no rule) that are unstable
Output: results/stability_mechanism.json. Run: pixi run python v8/78_stability_mechanism.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import deploy
import lib
from lib import EMB

sys.path.insert(0, str(lib.HERE / "bo"))
import stage1_eval as s1  # noqa: E402
from condition.whiten import fit_whitener, unit_rows  # noqa: E402

K, SHRINK, OLD_M, EXCL, CUT = 17, 0.075, 4000.0, 3000.0, 0.05
CUTS = (0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5)
CLS = ["intact", "moderate", "severe"]


def M_of(s, cls, efg):
    """Hand & Till M as stage1_eval: mean over thicket types and class pairs of AUC(better class, worse class)."""
    v = [s1.auc(s[(efg == t) & (cls == a)], s[(efg == t) & (cls == b)]) for t in s1.TYPES for a, b in s1.PAIRS]
    return float(np.nanmean(v))


def model(N, b):
    df = N[N.bioregion_id == b].reset_index(drop=True)
    role = df.role.to_numpy()
    good, aband, bad = role == "good", role == "unlabelled", role == "bad"
    crop = df.cultivated_test.to_numpy().astype(bool) & bad
    w = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), shrink=SHRINK, seed=lib.SEED)
    W = lambda X: unit_rows((unit_rows(np.asarray(X, np.float32)) - w.mu) @ w.W)  # noqa: E731
    iav = df.iav.to_numpy(float)
    elig = good & (df.d_old_m.to_numpy(float) > OLD_M) & ~(df.niaps_frac3.to_numpy() > 0)
    cutv = {c: float(np.nanquantile(iav[crop], c)) for c in CUTS}
    return {"df": df, "W": W, "Z": W(df[EMB].to_numpy(np.float32)), "xy": df[["x", "y"]].to_numpy(), "iav": iav,
            "elig": elig, "bad": bad, "aband": aband, "good": good, "crop": crop, "cut": cutv}


def topk_idx(Zq, xq, Zr, xr, k):
    """Indices (into the pool) of each query's k most similar references beyond EXCL."""
    S = Zq @ Zr.T
    ex = cKDTree(xq).sparse_distance_matrix(cKDTree(xr), EXCL, output_type="ndarray")
    if len(ex):
        S[ex["i"], ex["j"]] = -2.0
    return np.argpartition(-S, k - 1, axis=1)[:, :k]


def main():
    N = deploy.national(2022)
    N.attrs = {}
    m = model(N, 20)
    pl = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    pl = pl[pl["set"] == "plot"].reset_index(drop=True)
    pl["efg"] = pl["efg"].fillna("NA")
    cls, efg, piav = pl.cls.to_numpy(), pl.efg.to_numpy(), pl.iav.to_numpy(float)
    Zq, xq = m["W"](pl[EMB].to_numpy(np.float32)), pl[["x", "y"]].to_numpy()
    out = {"settings": {"k": K, "shrink": SHRINK, "old_km": OLD_M / 1e3, "cut": CUT, "invaded_excluded": "niaps_frac3 > 0"}}

    # 1. plot variability by class
    out["plot_iav"] = {t: {c: float(np.nanmedian(piav[(efg == t) & (cls == c)])) for c in CLS} for t in s1.TYPES}
    out["M_variability_alone"] = M_of(-piav, cls, efg)

    # 2. share of plots passing the cut (bioregion-20 cropland quantiles)
    out["cut_values_b20"] = m["cut"]
    out["plots_passing_cut"] = {str(c): {k: float(np.nanmean(piav[cls == k] <= v)) for k in CLS} for c, v in m["cut"].items()}
    iav = m["iav"]
    out["untransformed_passing_cut"] = {str(c): float(np.nanmean(iav[m["good"]] <= v)) for c, v in m["cut"].items()}

    # 3. neighbour composition with no stability rule
    allp = np.flatnonzero(m["elig"])
    idx = topk_idx(Zq, xq, m["Z"][allp], m["xy"][allp], K)
    nb_iav = iav[allp][idx]
    unst = nb_iav > m["cut"][CUT]
    out["neighbours_no_rule"] = {k: {"share_unstable": float(unst[cls == k].mean()),
                                     "mean_neighbour_iav": float(np.nanmean(nb_iav[cls == k]))} for k in CLS}
    out["pool_share_unstable"] = float(np.nanmean(iav[allp] > m["cut"][CUT]))

    # 4. M with different reference pools (converted pool = all converted points)
    conv = np.flatnonzero(m["bad"])
    mC = s1.knn_mean(Zq, xq, m["Z"][conv], m["xy"][conv], K, EXCL)
    stab = allp[iav[allp] <= m["cut"][CUT]]
    uns = allp[iav[allp] > m["cut"][CUT]]
    rng = np.random.default_rng(lib.SEED)
    pools = {"stable (cut 0.05)": stab, "all untransformed (no rule)": allp,
             "random subsample of all, size of stable": np.sort(rng.choice(allp, len(stab), replace=False)),
             "unstable only": uns}
    out["M_by_pool"] = {}
    for name, p in pools.items():
        mR = s1.knn_mean(Zq, xq, m["Z"][p], m["xy"][p], K, EXCL)
        d = mC / (mR + mC + lib.EPS)
        out["M_by_pool"][name] = {"n_pool": int(len(p)), "M_mref": M_of(-mR, cls, efg), "M_dor_converted": M_of(d, cls, efg),
                                  "median_mref": {k: float(np.nanmedian(mR[cls == k])) for k in CLS},
                                  "median_dor": {k: float(np.nanmedian(d[cls == k])) for k in CLS}}

    # 5. national
    rows = []
    for b in s1.REGIONS:
        mb = model(N, b)
        if mb["crop"].sum() < 40 or mb["good"].sum() < 40:
            continue
        iv, c = mb["iav"], mb["cut"][CUT]
        allb = np.flatnonzero(mb["elig"])
        ob = np.flatnonzero(mb["aband"])
        share = np.nan
        if len(allb) >= K and len(ob):
            ob = ob if len(ob) <= 1500 else np.sort(np.random.default_rng([lib.SEED, b]).choice(ob, 1500, replace=False))
            ii = topk_idx(mb["Z"][ob], mb["xy"][ob], mb["Z"][allb], mb["xy"][allb], K)
            share = float((iv[allb][ii] > c).mean())
            gi = np.flatnonzero(mb["good"])
            gi = gi if len(gi) <= 1500 else np.sort(np.random.default_rng([lib.SEED, b, 1]).choice(gi, 1500, replace=False))
            ig = topk_idx(mb["Z"][gi], mb["xy"][gi], mb["Z"][allb], mb["xy"][allb], K)
            share_g = float((iv[allb][ig] > c).mean())
        rows.append({"bioregion": b, "iav_old_field": float(np.nanmedian(iv[mb["aband"]])),
                     "iav_untransformed": float(np.nanmedian(iv[mb["good"]])),
                     "iav_stable_ref": float(np.nanmedian(iv[mb["elig"] & (iv <= c)])) if (mb["elig"] & (iv <= c)).any() else None,
                     "iav_cropland": float(np.nanmedian(iv[mb["crop"]])), "cut_value": c,
                     "untransformed_passing": float(np.nanmean(iv[mb["good"]] <= c)),
                     "old_field_neighbours_unstable": share, "untransformed_neighbours_unstable": share_g,
                     "pool_unstable": float(np.nanmean(iv[allb] > c))})
    R = pd.DataFrame(rows)
    out["national_rows"] = rows
    out["national_medians"] = R.drop(columns="bioregion").median(numeric_only=True).to_dict()
    out["old_field_iav_above_untransformed"] = int((R.iav_old_field > R.iav_untransformed).sum())
    out["old_field_neighbours_more_unstable"] = int((R.old_field_neighbours_unstable > R.untransformed_neighbours_unstable).sum())
    out["n_bioregions"] = int(len(R))
    (lib.HERE / "results" / "stability_mechanism.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "national_rows"}, indent=1, default=float))


if __name__ == "__main__":
    main()
