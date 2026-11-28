"""v8 14b: the own-ring bad pool (forest E51) scores only the probes with >= 25
converted points 3-8 km away, so its numbers in 14 are on a different, smaller
set. Re-score the current global pools on exactly that set and compare like with like.
Output: v8/results/sampling_ring_subset.json
"""
from __future__ import annotations

import importlib.util
import json

import numpy as np
from scipy.spatial import cKDTree

import lib
from lib import metrics

spec = importlib.util.spec_from_file_location("s14", lib.HERE / "14_sampling.py")
s14 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(s14)


def main():
    d = lib.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    Zq, xyq = d.probes()
    st = -d.good["iav"].to_numpy()
    hi = np.flatnonzero(st >= np.quantile(st, 0.75))
    lo = np.flatnonzero(st <= np.quantile(st, 0.10))
    pools = {"plain": (d.Zg, d.xy_g, d.Zb, d.xy_b),
             "stable": (d.Zg[np.setdiff1d(hi, lo)], d.xy_g[np.setdiff1d(hi, lo)],
                        np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]]))}
    res = {}
    for kind, (G, xg, B, xb) in pools.items():
        ring = s14.local_scores(Zq, xyq, G, xg, B, xb, "all", 0, "ring", np.random.default_rng(42))
        glob = s14.global_scores(Zq, xyq, G, xg, B, xb)
        m = np.isfinite(ring["dor"])
        cls = d.cls[m[:n_plot]]
        res[kind] = {"n_plots": int(m[:n_plot].sum()), "n_conv": int(m[n_plot:].sum()),
                     "classes": {c: int((cls == c).sum()) for c in ("intact", "moderate", "severe")}}
        for name, sc in (("global all (current)", glob), ("all within 50 km, own 3-8 km ring", ring)):
            for s in ("dor", "axis"):
                v = sc[s].astype(float).copy()
                v[~m] = np.nan
                r = metrics(d.cls, v[:n_plot], v[n_plot:])
                r["bacc3"] = lib.ordinal_bacc(d.cls, v[:n_plot], fold, xy=d.xy_p)
                res[kind][f"{name} | {s}"] = {k: round(float(r[k]), 4) for k in s14.KEEP}
    (lib.HERE / "results" / "sampling_ring_subset.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
