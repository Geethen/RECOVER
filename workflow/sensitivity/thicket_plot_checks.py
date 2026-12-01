"""Thicket-plot checks with the deployed model: exclusion radius, DoR correlogram, k sweep, geographic neighbours.

These are the deployed-model versions of the tests in sensitivity/exclusion_radius.py (radius),
sensitivity/spatial_autocorrelation.py (part 3, DoR correlogram) and sensitivity/k_and_scope.py (k sweep), and add a
geographic-neighbour test. Those scripts use a simpler two-pool set-up (shared.Data: k 25, shrink 0.2, stable quarter
vs converted + variable untransformed points).

Here every arm uses scorer.build(N, 20, 2022) (national_points_v3 and the deployed scorer.CONFIG: k, shrinkage,
stability cut, 2 km old-field buffer, invaded points never references, adjacent-bioregion pool, deployed combination of
the available sub-scores conv / adj / niaps). Probes: the 2,353 SBAPP training plots of the thicket condition map
(points.parquet set "plot"), whitened with the bioregion-20 whitener; and the stable reference points themselves
(self-scored).
  A. exclusion radius: none (self-matches allowed), 0 (exact duplicates only), 0.5, 1, 2, 3 (deployed), 5, 10 km,
     applied to every pool -> plot AUC intact vs severe, rho3; median self-scored DoR of the reference points.
  B. DoR correlogram (3 km, deployed): Moran-type pair correlation per distance bin (pair_sample / by_bin of
     sensitivity/spatial_autocorrelation.py) among the self-scored reference points and among the plots.
  C. k sweep (embedding neighbours, 3 km): k = 1, 5, 10, 17, 25, 35, 50, 100.
  D. geographic neighbours, same rule for every pool: "geo 35" = the 35 ground-nearest points beyond 3 km;
     "geo 500 -> emb 35" = the 35 embedding-nearest among the 500 ground-nearest beyond 3 km; with the median
     ground distance of the selected reference neighbours (and of the deployed embedding neighbours).

Inputs: data/points/points.parquet, data/points/national_points_v3.parquet, data/points/niaps_national_v3.parquet
Outputs: results/s3_thicket_deployed.json
Run: pixi run python workflow/sensitivity/thicket_plot_checks.py
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import paths
import scorer
import shared

B = 20
sa = paths.load_script("sensitivity/spatial_autocorrelation.py", "sa")


def emb_m(Zq, xq, pool, k, r, want_km=False):
    """Mean cosine distance to the k embedding-nearest pool rows; rows within r (m) of the probe excluded
    (r None: no exclusion). NaN where fewer than k rows remain. Optionally the median ground km of the k."""
    Zr, xr, tr = pool
    ex = [[] for _ in range(len(Zq))] if r is None else tr.query_ball_point(xq, r)
    out = np.full(len(Zq), np.nan)
    km = np.full(len(Zq), np.nan)
    for a in range(0, len(Zq), 512):
        S = Zq[a:a + 512] @ Zr.T
        for i in range(S.shape[0]):
            s = S[i]
            if ex[a + i]:
                s = s.copy()
                s[ex[a + i]] = -np.inf
            if np.isfinite(s).sum() < k:
                continue
            o = np.argpartition(-s, k - 1)[:k]
            out[a + i] = (1.0 - s[o]).mean()
            if want_km:
                km[a + i] = np.median(np.hypot(*(xr[o] - xq[a + i]).T)) / 1000
    return (out, km) if want_km else out


def geo_m(Zq, xq, pool, k, n):
    """Mean cosine distance to the k embedding-nearest among the n ground-nearest rows beyond 3 km (n = k:
    the k ground-nearest), and the median ground km of the selected rows."""
    Zr, xr, tr = pool
    out, km = np.full(len(Zq), np.nan), np.full(len(Zq), np.nan)
    dd, ii = tr.query(xq, min(n + 800, len(xr)))
    for i in range(len(Zq)):
        ok = np.isfinite(dd[i]) & (dd[i] > scorer.EXCL)
        c, g = ii[i][ok][:n], dd[i][ok][:n]
        if len(c) < k:
            continue
        d = 1.0 - Zr[c] @ Zq[i]
        o = np.argsort(d)[:k]
        out[i], km[i] = d[o].mean(), np.median(g[o]) / 1000
    return out, km


def full_dor(m, f):
    """Deployed combination (mean of the available sub-scores) with the m-function f(pool) -> m per probe."""
    mg = f(m.pools["good"])
    # deployed combination scorer.combine
    return scorer.combine({t: (lambda mc: mc / (mg + mc + shared.EPS))(f(m.pools[t])) for t in scorer.TERMS if t in m.pools})


def met(cls, v):
    r = shared.metrics(cls, v)
    return {"auc_is": round(r["auc_is"], 4), "rho3": round(r["rho3"], 4), "n": r["n"]}


def main():
    t0 = time.time()
    N = scorer.national(2022)
    m = scorer.build(N, B, 2022)
    P = pd.read_parquet(paths.POINTS / "points.parquet")
    P = P[(P["set"] == "plot") & P[shared.EMB].notna().all(axis=1)].reset_index(drop=True)
    cls = P["cls"].to_numpy()
    Zp = np.ascontiguousarray(m.whiten(P[shared.EMB].to_numpy(np.float32)), np.float32)
    xp = P[["x", "y"]].to_numpy(float)
    Zs, xs, _ = m.pools["good"]
    res = {"bioregion": B, "config": scorer.CONFIG, "settings": scorer._C, "info": m.info, "n_plots": len(P)}
    print(json.dumps(m.info), flush=True)
    # check: emb_m at 3 km and k = K equals scorer.score
    ref = scorer.score(m, Zp, xp, whitened=True)
    mine = full_dor(m, lambda pool: emb_m(Zp, xp, pool, scorer.K, scorer.EXCL))
    res["check_max_abs_diff_vs_deploy"] = float(np.nanmax(np.abs(ref - mine)))
    print("check", res["check_max_abs_diff_vs_deploy"], flush=True)

    # A. exclusion radius
    res["radius"] = {}
    for r in (None, 0.0, 500.0, 1000.0, 2000.0, 3000.0, 5000.0, 10000.0):
        vp = full_dor(m, lambda pool: emb_m(Zp, xp, pool, scorer.K, r))
        vs = full_dor(m, lambda pool: emb_m(Zs, xs, pool, scorer.K, r))
        name = "none" if r is None else f"{r / 1000:g} km"
        res["radius"][name] = {**met(cls, vp), "median_dor_reference_self": round(float(np.nanmedian(vs)), 4),
                               "median_dor_plot_intact": round(float(np.nanmedian(vp[cls == "intact"])), 4)}
        print("radius", name, res["radius"][name], f"({time.time() - t0:.0f}s)", flush=True)

    # B. DoR correlogram at the deployed settings
    rng = np.random.default_rng(shared.SEED)
    res["bins_km"] = sa.LAB
    for name, Zq, xq in (("dor_corr_references", Zs, xs), ("dor_corr_plots", Zp, xp)):
        v = scorer.score(m, Zq, xq, whitened=True).astype(float)
        ok = np.isfinite(v)
        Zq, xq, v = Zq[ok], xq[ok], v[ok]
        z = (v - v.mean()) / v.std()
        ia, ib, dd = sa.pair_sample(xq, xq, rng, True)
        res[name] = sa.by_bin(dd, z[ia] * z[ib])
        print(name, " ".join(f"{lab}:{res[name][lab]['mean']}" for lab in sa.LAB), flush=True)

    # C. k sweep
    res["k"] = {}
    for k in (1, 5, 10, 17, 25, 35, 50, 100):
        vp = full_dor(m, lambda pool: emb_m(Zp, xp, pool, k, scorer.EXCL))
        res["k"][str(k)] = met(cls, vp)
        print("k", k, res["k"][str(k)], flush=True)

    # D. geographic neighbours
    _, km_emb = emb_m(Zp, xp, m.pools["good"], scorer.K, scorer.EXCL, want_km=True)
    res["neighbours"] = {f"emb {scorer.K} (deployed)": {**met(cls, ref), "median_km_reference_neighbours":
                                               round(float(np.nanmedian(km_emb)), 1)}}
    for name, n in ((f"geo {scorer.K}", scorer.K), (f"geo 100 -> emb {scorer.K}", 100), (f"geo 250 -> emb {scorer.K}", 250),
                    (f"geo 500 -> emb {scorer.K}", 500)):
        kms = {}
        def f(pool, n=n):
            v, km = geo_m(Zp, xp, pool, scorer.K, n)
            kms.setdefault("good", km)        # first call is the reference pool
            return v
        v = full_dor(m, f)
        res["neighbours"][name] = {**met(cls, v), "median_km_reference_neighbours":
                                   round(float(np.nanmedian(kms["good"])), 1)}
        print(name, res["neighbours"][name], f"({time.time() - t0:.0f}s)", flush=True)

    (paths.RESULTS / "s3_thicket_deployed.json").write_text(json.dumps(res, indent=1, default=float))


if __name__ == "__main__":
    main()
