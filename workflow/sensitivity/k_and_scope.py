"""Sensitivity to k (number of nearest references) and to reference scope (bioregion vs local) after the 3 km exclusion.

The k = 25 references are the nearest in the whitened EMBEDDING space, not the nearest on the ground. Geographic
control comes only from the pool: the whole bioregion (deployed "bio", most pixels) or a local pool around the
point (deployed "loc": 8-50 km ring). This test uses bioregion 20 (2022, stable pools, whitener fitted as in the
deployed method):
  k   in 1, 5, 10, 25, 50, 100, 250
  scope  bio   = every reference of the bioregion beyond 3 km
         local = good: nearest 1,920 stable untransformed points 3-50 km; bad: every bad-pool point 3-50 km
Per arm: auc_is, rho3, bacc3 on the 2,353 SBAPP plots; terrain leakage = mean over the three classes of the
within-class Spearman of DoR with elevation (Copernicus GLO-30) and with slope (0 = score carries no terrain
beyond what the class explains); median ground distance (km) to the k selected good references.

Inputs: data/points/points.parquet, data/points/dem_cop30_b20.parquet (inputs/dem_covariates_albany.py)
Outputs: results/k_and_scope.json
Run: pixi run python workflow/sensitivity/k_and_scope.py
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import paths
import shared
from shared import EXCL_M, metrics

KS = [1, 5, 10, 25, 50, 100, 250]
LOCAL_N, MAX_M = 1920, 50_000.0


def bio_dist(Zq, xq, R, xr, ks):
    """{k: mean cos-dist to k nearest beyond 3 km}, and ground distance (m) of the 25 nearest."""
    ex = cKDTree(xr).query_ball_point(xq, EXCL_M)
    out = {k: np.empty(len(Zq)) for k in ks}
    gd = np.empty(len(Zq))
    kmax = max(ks)
    for i in range(len(Zq)):
        D = 1.0 - R @ Zq[i]
        if ex[i]:
            D[ex[i]] = np.inf
        idx = np.argpartition(D, kmax)[:kmax]
        idx = idx[np.argsort(D[idx])]
        for k in ks:
            out[k][i] = D[idx[:k]].mean()
        gd[i] = np.median(np.hypot(*(xr[idx[:25]] - xq[i]).T))
    return out, gd


def local_dist(Zq, xq, R, xr, ks, nearest):
    t = cKDTree(xr)
    out = {k: np.full(len(Zq), np.nan) for k in ks}
    gd = np.full(len(Zq), np.nan)
    for i in range(len(Zq)):
        c = np.asarray(t.query_ball_point(xq[i], MAX_M), int)
        g = np.hypot(*(xr[c] - xq[i]).T)
        c, g = c[g > EXCL_M], g[g > EXCL_M]
        if nearest and len(c) > LOCAL_N:
            o = np.argsort(g, kind="stable")[:LOCAL_N]
            c, g = c[o], g[o]
        D = 1.0 - R[c] @ Zq[i]
        o = np.argsort(D)
        for k in ks:
            if len(c) >= k:
                out[k][i] = D[o[:k]].mean()
        if len(c) >= 25:
            gd[i] = np.median(g[o[:25]])
    return out, gd


def main():
    t0 = time.time()
    d = shared.Data()
    fold = d.folds().fold
    dem = d.plots[["pid"]].merge(pd.read_parquet(paths.POINTS / "dem_cop30_b20.parquet"), on="pid", how="left")
    st = -d.good["iav"].to_numpy()
    hi = np.flatnonzero(st >= np.quantile(st, 0.75))
    lo = np.flatnonzero(st <= np.quantile(st, 0.10))
    gi = np.setdiff1d(hi, lo)
    G, xg = d.Zg[gi], d.xy_g[gi]
    B, xb = np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]])
    Zq, xq = d.Zp, d.xy_p

    res = {}
    for scope in ("bio", "local"):
        if scope == "bio":
            (mg, gd), (mb, _) = bio_dist(Zq, xq, G, xg, KS), bio_dist(Zq, xq, B, xb, KS)
        else:
            (mg, gd), (mb, _) = local_dist(Zq, xq, G, xg, KS, True), local_dist(Zq, xq, B, xb, KS, False)
        for k in KS:
            v = mb[k] / (mg[k] + mb[k] + shared.EPS)
            m = metrics(d.cls, v)
            ok = np.isfinite(v)
            terr = {}
            for col in ("elev", "slope"):
                rs = [spearmanr(v[(d.cls == c) & ok], dem[col].to_numpy()[(d.cls == c) & ok]).statistic
                      for c in ("intact", "moderate", "severe")]
                terr[f"rho_within_class_{col}"] = round(float(np.mean(rs)), 3)
            r = {"auc_is": round(m["auc_is"], 4), "rho3": round(m["rho3"], 4),
                 "bacc3": round(float(shared.ordinal_bacc(d.cls, v, fold, xy=d.xy_p)), 4),
                 "coverage": round(float(ok.mean()), 3), **terr,
                 "median_km_to_25_good": round(float(np.nanmedian(gd)) / 1000, 1)}
            res[f"{scope} | k={k}"] = r
            print(f"{scope:5s} k={k:<4d} " + "  ".join(f"{a} {b}" for a, b in r.items()) + f"  ({time.time() - t0:.0f}s)",
                  flush=True)
    (paths.RESULTS / "k_and_scope.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
