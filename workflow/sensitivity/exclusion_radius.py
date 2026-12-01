"""Exclusion radius test: does the DoR change sharply if references closer than 3 km stay in the pools?

Bioregion 20 (Albany Thicket), 2022 embedding, whitener fitted as in the deployed method (shared.Data), k = 25, plain
pools (all untransformed vs converted) and stability pools (stable quarter vs converted + 10% most variable
untransformed). Radii: none (no exclusion at all, a point can match itself), 0 km (exact duplicates only), 0.5, 1, 2,
2.5, 3 (deployed), 5, 10, 25 km. Three probe sets:
  plots      2,353 SBAPP training plots (labelled, not in any pool) -> AUC / rho3 / bacc3
  conv       1,500 cropland probes drawn FROM the converted pool
  self_good  2,000 stable untransformed points drawn FROM the good pool (the population of the calibration's upper
             knot)
For conv and self_good the median DoR shows the shift the calibration knots would see. The deployed-model version of
this test is in sensitivity/thicket_plot_checks.py.

Inputs: data/points/points.parquet, data/points/niaps.parquet (via shared.Data)
Outputs: results/exclusion_radius.json
Run: pixi run python workflow/sensitivity/exclusion_radius.py
"""
import json
import time

import numpy as np
from scipy.spatial import cKDTree

import paths
import shared
from shared import EMB, metrics

RADII = [None, 0.0, 500.0, 1000.0, 2000.0, 2500.0, 3000.0, 5000.0, 10000.0, 25000.0]


def excl_lists(xyq, xyr, r):
    if r is None:
        return [[] for _ in range(len(xyq))]
    return cKDTree(xyr).query_ball_point(xyq, r)


def dor(Zq, xyq, G, xg, B, xb, r):
    mg = shared.knn_global(Zq, G, excl_lists(xyq, xg, r))
    mb = shared.knn_global(Zq, B, excl_lists(xyq, xb, r))
    return mb / (mg + mb + shared.EPS)


def main():
    t0 = time.time()
    d = shared.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    st = -d.good["iav"].to_numpy()
    hi = np.flatnonzero(st >= np.quantile(st, 0.75))
    lo = np.flatnonzero(st <= np.quantile(st, 0.10))
    rng = np.random.default_rng(shared.SEED)
    self_g = np.sort(rng.choice(hi, min(2000, len(hi)), replace=False))

    Zq = np.vstack([d.Zp, d.Zb[d.conv_probe], d.Zg[self_g]]).astype(np.float32)
    xyq = np.vstack([d.xy_p, d.xy_b[d.conv_probe], d.xy_g[self_g]])
    n_conv = len(d.conv_probe)

    # distance from each plot to its nearest reference (context for what each radius removes)
    dn = np.minimum(d.tg.query(d.xy_p)[0], d.tb.query(d.xy_p)[0])
    near = {f"plots_with_ref_within_{km}km": round(float(np.mean(dn <= km * 1000)), 4)
            for km in (0.5, 1, 2, 2.5, 3, 5)}

    pools = {"plain": (d.Zg, d.xy_g, d.Zb, d.xy_b),
             "stable": (d.Zg[np.setdiff1d(hi, lo)], d.xy_g[np.setdiff1d(hi, lo)],
                        np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]]))}
    res = {"nearest_ref": near}
    for kind, (G, xg, B, xb) in pools.items():
        for r in RADII:
            v = dor(Zq, xyq, G, xg, B, xb, r)
            vp, vc, vs = v[:n_plot], v[n_plot:n_plot + n_conv], v[n_plot + n_conv:]
            m = metrics(d.cls, vp, vc)
            name = "none" if r is None else f"{r / 1000:g} km"
            res[f"{kind} | {name}"] = {
                "auc_is": round(m["auc_is"], 4), "rho3": round(m["rho3"], 4),
                "bacc3": round(float(shared.ordinal_bacc(d.cls, vp, fold, xy=d.xy_p)), 4),
                "auc_int_vs_conv": round(m["auc_int_vs_conv"], 4),
                "med_plot_intact": round(m["med_intact"], 4), "med_plot_severe": round(m["med_severe"], 4),
                "med_conv_probe": round(float(np.nanmedian(vc)), 4),
                "med_stable_self": round(float(np.nanmedian(vs)), 4),
                "gap_stable_minus_conv": round(float(np.nanmedian(vs) - np.nanmedian(vc)), 4)}
            print(f"{kind:6s} {name:7s} " + "  ".join(f"{k} {x}" for k, x in res[f'{kind} | {name}'].items())
                  + f"  ({time.time() - t0:.0f}s)", flush=True)
    (paths.RESULTS / "exclusion_radius.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(near))


if __name__ == "__main__":
    main()
