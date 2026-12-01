"""Per-bioregion AUC of untransformed vs cropland points at the deployed settings, with 95% cell-bootstrap intervals.

Replaces workflow/evaluation/crossval_bioregions.py, which hard-codes the settings used before tuning. Same
out-of-fold design as evaluator_fast.region: knndm folds, TWCV weights, per-fold whitener, 3 km exclusion, invaded
points never references. Two rules are scored on the same probes: "dor" = the deployed DoR; "baseline" = a simpler
score (all untransformed points farther than old_km from old fields against converted points only, same k).
Interval: bootstrap over 10 km cells, 300 draws.
Inputs: the evaluator context of evaluator_fast.py (national sample, knndm folds, TWCV weights) and the deployed
setting P below.
Outputs: results/crossval_bioregions_v3_oofw_nested_inv.parquet and a .json with the same rows plus the settings
(columns as workflow/evaluation/crossval_bioregions.py, used by the validation figure and Table S1).
Run: cd workflow/tuning/optenv && pixi run python ../auc_by_bioregion.py      (ONLY=20,28 limits the bioregions)
Imported by nested_auc_outer.py (boot_ci, wauc, P).
"""
import paths
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluator_fast as ne          # noqa: E402

import shared  # noqa: E402
s1 = ne.s1
import knndm                           # noqa: E402

NBOOT, CELL = 300, 10_000.0
P = {**s1.DEPLOYED, "k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25,
     "excl_km": 3.0, "no_inv_ref": True}


def boot_ci(y, s, w, cell, rng):
    ok = np.isfinite(s)
    y, s, w, cell = y[ok], s[ok], w[ok], cell[ok]
    u, inv = np.unique(cell, return_inverse=True)
    if len(u) < 5:
        return (np.nan, np.nan)
    o = np.argsort(s, kind="stable")
    ys, ss, ws, cs = y[o], s[o], w[o].astype(np.float64), inv[o]
    g = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1
    ng = int(g[-1]) + 1
    pos, neg = ys.astype(np.float64), (~ys).astype(np.float64)
    v = []
    for _ in range(NBOOT):
        m = np.bincount(rng.integers(0, len(u), len(u)), minlength=len(u))[cs]
        if (m * ys).sum() < 5 or (m * ~ys).sum() < 5:
            v.append(np.nan)
            continue
        wm = ws * m
        Wp = np.bincount(g, weights=wm * pos, minlength=ng)
        Wn = np.bincount(g, weights=wm * neg, minlength=ng)
        v.append(float((Wp * (np.cumsum(Wn) - 0.5 * Wn)).sum() / (Wp.sum() * Wn.sum())))
    return tuple(np.nanpercentile(v, [2.5, 97.5]))


def wauc(y, s, w):
    ok = np.isfinite(s)
    y, s, w = y[ok], s[ok], w[ok]
    if y.sum() < 5 or (~y).sum() < 5:
        return np.nan
    o = np.argsort(s, kind="stable")
    ys, ss, ws = y[o], s[o], w[o]
    g = np.cumsum(np.r_[True, ss[1:] != ss[:-1]]) - 1
    ng = int(g[-1]) + 1
    Wp = np.bincount(g, weights=ws * ys, minlength=ng)
    Wn = np.bincount(g, weights=ws * ~ys, minlength=ng)
    return float((Wp * (np.cumsum(Wn) - 0.5 * Wn)).sum() / (Wp.sum() * Wn.sum()))


def region(C, R):
    Y = C.Y[2022]
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    far = s1.far_rule(R.d_old, P["old_km"])
    far_ref = far & ~R.inv_any
    fold, xy, iav = R.fold, R.xy, R.iav
    out = {"dor": [], "baseline": [], "y": [], "w": [], "xy": []}
    for f in range(R.fr_k):
        w = ne.whitener(R.stats[f], float(P["shrink"]))
        Z = ne.wrows(R.Xu, w)
        ia_probe = R.ia_probe[f]
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([shared.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(R.good & (fold != f))
        st = G[(iav[G] <= np.nanquantile(iav[R.crop & (fold != f)], P["cut"])) & far_ref[G]]
        q = np.flatnonzero((R.nat_probe | R.crop) & (fold == f))
        if not len(q):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        pB, p0 = ne.Pool(Z[Bi], xy[Bi]), ne.Pool(Z[G[far[G]]], xy[G[far[G]]])
        r0 = ne.knn_many({"G0": p0, "B": pB}, Z[q], xy[q], k, (excl,))
        base = s1.dor(r0[("G0", excl)], r0[("B", excl)])
        if len(st) >= max(s1.MIN_STABLE, k):
            cn = np.flatnonzero(R.core & (fold != f))
            use_adj = len(ia_pool) >= k
            pools = {"G": ne.Pool(Z[st], xy[st]), "B": pB}
            if use_adj:
                pools["A"] = ne.Pool(ne.wrows(Y.Xu[R.oth[ia_pool]], w), R.xyo[ia_pool])
            if R.use_inv and len(cn) >= k:
                pools["I"] = ne.Pool(Z[cn], xy[cn])
            r = ne.knn_many(pools, Z[q], xy[q], k, (excl,))
            dor = s1.combine([s1.dor(r[("G", excl)], r[(n, excl)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])
        else:
            dor = np.full(len(q), np.nan)
        out["dor"].append(dor)
        out["baseline"].append(base)
        out["y"].append(R.nat_probe[q])
        out["w"].append(R.wt[q])
        out["xy"].append(xy[q])
    c = {x: np.concatenate(v) for x, v in out.items()}
    cell = (np.floor(c["xy"][:, 0] / CELL) * 1e6 + np.floor(c["xy"][:, 1] / CELL)).astype(np.int64)
    lab = np.flatnonzero(R.good | R.crop)
    ess = knndm.weight_diagnostics(R.wt[lab])["ess_fraction"]
    rows = []
    for rule in ("baseline", "dor"):
        s = c[rule]
        ci = boot_ci(c["y"], s, c["w"], cell, np.random.default_rng(shared.SEED))
        rows.append({"region": str(int(R.b)), "rule": rule, "auc_twcv": wauc(c["y"], s, c["w"]), "ci_lo": ci[0],
                     "ci_hi": ci[1], "auc_unweighted": wauc(c["y"], s, np.ones(len(s))),
                     "scored_share": float(np.isfinite(s).mean()), "n_natural": int(c["y"].sum()),
                     "n_crop": int((~c["y"]).sum()), "ess_frac": float(ess)})
    print(f"{int(R.b):>4}: base {rows[0]['auc_twcv']:.3f} dor {rows[1]['auc_twcv']:.3f} "
          f"[{rows[1]['ci_lo']:.3f}, {rows[1]['ci_hi']:.3f}] ess {ess:.2f}", flush=True)
    return rows


def main():
    C = ne.Ctx()
    rows = []
    import os
    only = [int(x) for x in os.environ.get("ONLY", "").split(",") if x]
    for b in (only or s1.REGIONS):
        R = C.R[b]
        if R.ok:
            rows += region(C, R)
    res = pd.DataFrame(rows)
    out = paths.RESULTS / "crossval_bioregions_v3_oofw_nested_inv.parquet"
    res.to_parquet(out, index=False)
    piv = res.pivot(index="region", columns="rule", values="auc_twcv")
    print("median dor", round(piv.dor.median(), 4), "baseline", round(piv.baseline.median(), 4), "n", len(piv))
    (out.with_suffix(".json")).write_text(json.dumps({"params": P, "regions": res.to_dict("records")}, indent=1,
                                                     default=float))


if __name__ == "__main__":
    main()
