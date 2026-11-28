"""v8 experiment 10: a reference-only condition score (no converted end-member).

Review suggestion 3 (2026-10-13): degradation (encroachment, erosion, invasion,
karroid shrub) is not "becoming cropland", so score atypicality against the
intact references alone and express it on the references' own scale:

  m_good     mean cosine distance to the k = 25 nearest good references
             (shrunk-whitened space, 3 km exclusion), as in DoR
  pct_glob   share of good references whose OWN m_good (3 km leave-out) is at
             least as large as the probe's: "as typical as X% of reference sites".
             A monotone transform of m_good, so it ranks identically; its value
             is the interpretable part (and a split-conformal p-value for "this
             point belongs with the references", under exchangeability)
  pct_loc    the same, but the reference null is the references within 30 km
             (3 km excluded; >= 30 of them, else the global null) -- comparable
             between dense and sparse parts of the domain
  centroid   Euclidean distance to the reference mean in the whitened space
             (a shrunk Mahalanobis distance; agy's suggestion)

Pools: all natural points, and the stable quarter (least inter-annual change).
Compared with DoR (all natural vs converted) and the v8 best DoR rule, on:
  A. the 2,353 thicket plots (bioregion 20), out of fold as 01/09: rho3, AUCs,
     3-class balanced accuracy, plus the share of each class flagged atypical
     at pct < 0.05 / 0.10 (cropland probes included);
  B. natural vs cropland in every bioregion of the national sample, knndm folds
     + TWCV weights exactly as 08 (the reference null and pools from the other
     folds only).
Output: v8/results/reference_only.json, v8/results/reference_only_bioregions.parquet
Run:    pixi run python v8/10_reference_only.py
"""
from __future__ import annotations

import importlib.util
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import lib
from lib import EMB, EXCL_M, knn_global, metrics

spec8 = importlib.util.spec_from_file_location("gb", lib.HERE / "08_good_vs_bad.py")
gb = importlib.util.module_from_spec(spec8)
spec8.loader.exec_module(gb)
sys.path.insert(0, str(lib.HERE.parent / "pipeline" / "src"))
from condition.folds import knndm_folds        # noqa: E402
from condition.whiten import fit_whitener      # noqa: E402
import knndm                                   # noqa: E402

OUT = lib.HERE / "results"
LOC_M, LOC_MIN = 30_000.0, 30


def ref_null(Zg, xyg):
    """Each reference's own m_good against the others, 3 km excluded (itself too)."""
    ex = cKDTree(xyg).query_ball_point(xyg, EXCL_M)
    return knn_global(Zg, Zg, ex)


def pct_global(m, null):
    s = np.sort(null[np.isfinite(null)])
    return 1.0 - np.searchsorted(s, m, side="left") / len(s)      # share of null >= m


def pct_local(m, xyq, null, xyg):
    out = pct_global(m, null)
    ok = np.isfinite(null)
    t = cKDTree(xyg[ok])
    nv = null[ok]
    for i, ix in enumerate(t.query_ball_point(xyq, LOC_M)):
        if not np.isfinite(m[i]):
            continue
        ix = np.asarray(ix, int)
        if len(ix):
            far = np.hypot(*(xyg[ok][ix] - xyq[i]).T) > EXCL_M
            ix = ix[far]
        if len(ix) >= LOC_MIN:
            out[i] = np.mean(nv[ix] >= m[i])
    return out


def ref_scores(Zq, xyq, Zg, xyg):
    exg = cKDTree(xyg).query_ball_point(xyq, EXCL_M)
    m = knn_global(Zq, Zg, exg)
    null = ref_null(Zg, xyg)
    return {"neg_m_good": -m, "pct_glob": pct_global(m, null),
            "pct_loc": pct_local(m, xyq, null, xyg),
            "neg_centroid": -np.linalg.norm(Zq - Zg.mean(0), axis=1)}


# ------------------------------------------------------------------ A. thicket
def thicket():
    t0 = time.time()
    d = lib.Data()
    fold = d.folds().fold
    n = len(d.plots)
    Zq, xyq = d.probes()
    cls_all = np.r_[d.cls, np.array(["converted"] * (len(Zq) - n))]
    stable = -d.good["iav"].to_numpy()
    pools = {"all": np.arange(len(d.Zg)),
             "stable25": np.flatnonzero(stable >= np.nanquantile(stable, 0.75))}
    sc = pd.read_parquet(OUT / "scores_2022.parquet")
    r3 = pd.read_parquet(OUT / "scores_round3_2022.parquet")
    S = {"DoR all vs converted": sc["global|all|conv|dor"].to_numpy(float),
         "DoR stable25 vs conv+unstable10": r3["r3|stable_top25|conv+unstable10|dor"].to_numpy(float)}
    for pname, gi in pools.items():
        for k, v in ref_scores(Zq, xyq, d.Zg[gi], d.xy_g[gi]).items():
            S[f"ref-only {pname} {k}"] = v
    res = {}
    for name, v in S.items():
        m = metrics(d.cls, v[:n], v[n:])
        m["bacc3"] = lib.ordinal_bacc(d.cls, v[:n], fold, xy=d.xy_p)
        r = {k: m[k] for k in ("auc_is", "auc_im", "auc_ms", "rho3", "d_is", "bacc3",
                               "auc_int_vs_conv", "auc_sev_vs_conv")}
        if "pct" in name:
            for a in (0.05, 0.10):
                r[f"flag{int(a * 100)}"] = {c: float(np.nanmean(v[cls_all == c] < a))
                                            for c in ("intact", "moderate", "severe", "converted")}
            r["median"] = {c: float(np.nanmedian(v[cls_all == c]))
                           for c in ("intact", "moderate", "severe", "converted")}
        res[name] = r
    print(f"thicket done in {time.time() - t0:.0f}s")
    tab = pd.DataFrame({k: {kk: vv for kk, vv in v.items() if not isinstance(vv, dict)}
                        for k, v in res.items()}).T
    with pd.option_context("display.width", 250):
        print(tab.round(3).to_string())
        for k, v in res.items():
            if "flag5" in v:
                print(f"{k:<34} median {v['median']}  flag<0.05 {v['flag5']}")
    return res


# ------------------------------------------------------------------ B. bioregions
def region(name, df, rng):
    t0 = time.time()
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < gb.MIN_LAB or crop.sum() < gb.MIN_LAB or aband.sum() < gb.MIN_ABAND:
        return None
    dom = good | aband
    W = fit_whitener(df.loc[dom, EMB].to_numpy(np.float32), seed=lib.SEED)
    Z = W(df[EMB].to_numpy(np.float32))
    xy = df[["x", "y"]].to_numpy()
    lab = np.flatnonzero(good | crop)
    fr = knndm_folds(xy[lab], xy[aband], seed=lib.SEED)
    tw = knndm.twcv_weights(xy[lab], xy[aband], fr.fold)
    fold = np.full(len(df), -1)
    fold[lab] = fr.fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw.weights
    probe = crop.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= gb.PROBE_CAP else rng.choice(gi, gb.PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    st = -df["iav"].to_numpy()
    names = ["dor_base", "ref_all", "ref_stable25", "pct_all", "centroid_all"]
    S = {k: np.full(len(df), np.nan) for k in names}
    for f in range(fr.k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        G = np.flatnonzero(good & (fold != f))
        B = np.flatnonzero((crop & (fold != f)) | built)
        exb = cKDTree(xy[B]).query_ball_point(xy[q], EXCL_M)
        exg = cKDTree(xy[G]).query_ball_point(xy[q], EXCL_M)
        mb = knn_global(Z[q], Z[B], exb)
        mg = knn_global(Z[q], Z[G], exg)
        S["dor_base"][q] = mb / (mg + mb + lib.EPS)
        S["ref_all"][q] = -mg
        S["pct_all"][q] = pct_global(mg, ref_null(Z[G], xy[G]))
        S["centroid_all"][q] = -np.linalg.norm(Z[q] - Z[G].mean(0), axis=1)
        v = st[G]
        Gs = G[v >= np.nanquantile(v, 0.75)]
        exs = cKDTree(xy[Gs]).query_ball_point(xy[q], EXCL_M)
        S["ref_stable25"][q] = -knn_global(Z[q], Z[Gs], exs)
    m = probe & (fold >= 0)
    y = good[m]
    rows = []
    base_pf = None
    for k in names:
        v = S[k]
        pf = np.array([gb.wauc(good[m & (fold == f)], v[m & (fold == f)], wt[m & (fold == f)])
                       for f in range(fr.k)])
        if k == "dor_base":
            base_pf = pf
        r = {"region": name, "score": k, "auc_twcv": gb.wauc(y, v[m], wt[m]),
             "auc": gb.wauc(y, v[m], None), "d_twcv": gb.wd(y, v[m], wt[m]),
             "folds_better": int(np.nansum(pf - base_pf > 1e-9)),
             "folds_worse": int(np.nansum(pf - base_pf < -1e-9)),
             "n_natural": int(y.sum()), "n_crop": int((~y).sum())}
        if k == "pct_all":
            r["crop_flag5"] = float(np.nanmean(v[m & crop] < 0.05))
            r["nat_flag5"] = float(np.nanmean(v[m & good] < 0.05))
        rows.append(r)
    base = rows[0]["auc_twcv"]
    for r in rows:
        r["d_auc_twcv"] = r["auc_twcv"] - base
    print(f"{name:>8}: " + "  ".join(f"{r['score']} {r['auc_twcv']:.3f}" for r in rows)
          + f"  ({time.time() - t0:.0f}s)")
    return rows


def bioregions():
    rng = np.random.default_rng(lib.SEED)
    N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    rows = []
    for b, df in N.groupby("bioregion_id"):
        r = region(str(int(b)), df.reset_index(drop=True), rng)
        if r:
            rows += r
    T = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    T = T[(T["set"] == "national") & (T["bioregion_id"] == 20)].reset_index(drop=True)
    r = region("20-thicket-blocks", T, rng)
    if r:
        rows += r
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "reference_only_bioregions.parquet", index=False)
    from scipy.stats import wilcoxon
    summ = {}
    for k, g in res.groupby("score"):
        dd = g["d_auc_twcv"].to_numpy()
        e = {"median_auc": float(g["auc_twcv"].median()), "min_auc": float(g["auc_twcv"].min()),
             "median_d_auc_vs_dor": float(np.median(dd)), "better": int((dd > 1e-9).sum()),
             "worse": int((dd < -1e-9).sum()), "n": int(len(dd))}
        if k != "dor_base" and np.any(dd != 0):
            e["wilcoxon_p"] = float(wilcoxon(dd).pvalue)
        if k == "pct_all":
            e["median_crop_flag5"] = float(g["crop_flag5"].median())
            e["median_nat_flag5"] = float(g["nat_flag5"].median())
        summ[k] = e
    print(json.dumps(summ, indent=1))
    return summ


def main():
    out = {"thicket": thicket(), "bioregions": bioregions()}
    (OUT / "reference_only.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
