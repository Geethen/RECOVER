"""Geographic instead of embedding neighbours (user, 2026-11-06). Same set-up as 67_k_and_scope.py.

  geo k      : the k GROUND-nearest references beyond 3 km (good and bad pool separately), m = mean cosine
               distance to them (no embedding selection at all)
  geo n -> 25: the n ground-nearest beyond 3 km, then the 25 embedding-nearest among them (n = 100, 250, 500;
               1,920 is the deployed-style local pool in 67_)
Output: results/geo_nearest.json. Run: pixi run python v8/68_geo_nearest.py
"""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

import lib
from lib import EXCL_M, metrics


def geo_m(Zq, xq, R, xr, n, k):
    """Mean cos-dist to the k embedding-nearest among the n ground-nearest refs beyond 3 km; also median km."""
    t = cKDTree(xr)
    m, gd = np.full(len(Zq), np.nan), np.full(len(Zq), np.nan)
    dd, ii = t.query(xq, n + 400)
    for i in range(len(Zq)):
        ok = np.isfinite(dd[i]) & (dd[i] > EXCL_M)
        c, g = ii[i][ok][:n], dd[i][ok][:n]
        if len(c) < k:
            continue
        D = 1.0 - R[c] @ Zq[i]
        o = np.argsort(D)[:k]
        m[i], gd[i] = D[o].mean(), np.median(g[o])
    return m, gd


def main():
    d = lib.Data()
    fold = d.folds().fold
    dem = d.plots[["pid"]].merge(pd.read_parquet(lib.HERE / "data" / "dem_cop30_b20.parquet"), on="pid", how="left")
    st = -d.good["iav"].to_numpy()
    hi = np.flatnonzero(st >= np.quantile(st, 0.75))
    lo = np.flatnonzero(st <= np.quantile(st, 0.10))
    gi = np.setdiff1d(hi, lo)
    G, xg = d.Zg[gi], d.xy_g[gi]
    B, xb = np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]])
    arms = [(f"geo {k}", k, k) for k in (10, 25, 50, 100, 250)] + [(f"geo {n} -> emb 25", n, 25) for n in (100, 250, 500)]
    res = {}
    for name, n, k in arms:
        mg, gd = geo_m(d.Zp, d.xy_p, G, xg, n, k)
        mb, _ = geo_m(d.Zp, d.xy_p, B, xb, n, k)
        v = mb / (mg + mb + lib.EPS)
        ok = np.isfinite(v)
        m = metrics(d.cls, v)
        terr = {f"rho_within_class_{c}": round(float(np.mean([
            spearmanr(v[(d.cls == q) & ok], dem[c].to_numpy()[(d.cls == q) & ok]).statistic
            for q in ("intact", "moderate", "severe")])), 3) for c in ("elev", "slope")}
        res[name] = {"auc_is": round(m["auc_is"], 4), "rho3": round(m["rho3"], 4),
                     "bacc3": round(float(lib.ordinal_bacc(d.cls, v, fold, xy=d.xy_p)), 4), **terr,
                     "median_km_good": round(float(np.nanmedian(gd)) / 1000, 1)}
        print(f"{name:18s} " + "  ".join(f"{a} {b}" for a, b in res[name].items()), flush=True)
    (lib.HERE / "results" / "geo_nearest.json").write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
