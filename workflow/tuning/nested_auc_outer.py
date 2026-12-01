"""Per-bioregion NESTED outer-fold AUCs for the validation figure (AUC by bioregion), with 95% intervals.

auc_by_bioregion.py scores every bioregion with the final setting, which was tuned on all data, so its AUCs are not
nested. Here each bioregion is scored with the setting that its outer fold of the nested search selected without it
(report.json folds[i].nested.params of the run folder RUN: the selection rule's pick, snapped when that met the
floors). Within the held-out bioregion the design is that of auc_by_bioregion.py and evaluator_fast.region: knndm
folds, TWCV weights, per-fold whitener, built-up points in the fold of their nearest labelled point, 3 km
exclusion, invaded points never references.
Outputs per bioregion: cropland AUC (TWCV-weighted, the figure's metric) and the simpler score at the same
setting; transformed AUC (mean of cropland and built-up AUCs, as auc_tr); invaded AUC (TWCV-weighted and
unweighted); adjacent AUC (unweighted, as the evaluator). 95% intervals: 10 km cell bootstrap, 300 draws (the
cells of all points in that AUC resampled together; for the transformed AUC both AUCs are recomputed per draw).
Check: auc_tr / auc_inv_w / auc_adj equal report.json pooled_outer.nested.per_bioregion (asserted to 1e-6:
float32 rounding), so the medians reproduce the reported outer medians.
--deployed also scores the final all-data setting (auc_by_bioregion.P) with the same code, for comparison.
Inputs: <RUN>/report.json (written by nested_search.py report) and the evaluator context of evaluator_fast.py.
Outputs: <RUN>/fig5a_nested_outer.json and <RUN>/fig5a_nested_outer.parquet.
Run: PYTHONIOENCODING=utf-8 pixi run python workflow/tuning/nested_auc_outer.py [--deployed]
"""
import json
import sys
from pathlib import Path

import paths

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import evaluator_fast as ne          # noqa: E402
import auc_by_bioregion as f5                # noqa: E402

import shared  # noqa: E402
s1 = ne.s1
RUN = paths.TUNING / "nested_v3"
NBOOT, CELL = 300, 10_000.0


def cells(xy):
    return (np.floor(xy[:, 0] / CELL) * 1e6 + np.floor(xy[:, 1] / CELL)).astype(np.int64)


def wauc_m(y, s, w):
    return f5.wauc(y, s, w)


def boot(parts, rng):
    """parts: list of (y, s, w, cell) AUC sets; one cell draw is shared by all sets; the statistic is the mean of
    the sets' AUCs (one set: that AUC). Returns the 2.5 and 97.5 percentiles."""
    ok = [np.isfinite(p[1]) for p in parts]
    parts = [tuple(a[o] for a in p) for p, o in zip(parts, ok)]
    allc = np.unique(np.concatenate([p[3] for p in parts]))
    if len(allc) < 5:
        return (np.nan, np.nan)
    idx = [np.searchsorted(allc, p[3]) for p in parts]
    v = []
    for _ in range(NBOOT):
        m = np.bincount(rng.integers(0, len(allc), len(allc)), minlength=len(allc))
        a = []
        for (y, s, w, _), ci in zip(parts, idx):
            mm = m[ci]
            if (mm * y).sum() < 5 or (mm * ~y).sum() < 5:
                a.append(np.nan)
                continue
            keep = mm > 0
            a.append(wauc_m(y[keep], s[keep], (w * mm)[keep]))
        v.append(np.nanmean(a) if np.isfinite(a).any() else np.nan)
    return tuple(float(x) for x in np.nanpercentile(v, [2.5, 97.5]))


def region(C, R, P):
    """evaluator_fast.region's score collection (same pools, same probes) plus the simpler score on the
    near-natural probes and cropland (auc_by_bioregion.region), keeping the coordinates for the cell bootstrap."""
    Y = C.Y[2022]
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    far = s1.far_rule(R.d_old, P["old_km"])
    far_ref = far & ~R.inv_any
    fold, xy, iav = R.fold, R.xy, R.iav
    acc = {n: {"s": [], "w": [], "xy": [], "b": []} for n in ("nat", "crop", "built", "inv", "adj")}
    for f in range(R.fr_k):
        w = ne.whitener(R.stats[f], float(P["shrink"]))
        Z = ne.wrows(R.Xu, w)
        ia_probe = R.ia_probe[f]
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([shared.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(R.good & (fold != f))
        st = G[(iav[G] <= np.nanquantile(iav[R.crop & (fold != f)], P["cut"])) & far_ref[G]]
        if len(st) < max(s1.MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        cn = np.flatnonzero(R.core & (fold != f))
        use_adj = len(ia_pool) >= k
        need_o = np.union1d(ia_pool, ia_probe) if use_adj else ia_pool[:0]
        Zo_rows = ne.wrows(Y.Xu[R.oth[need_o]], w) if len(need_o) else None
        Zo = lambda idx: Zo_rows[np.searchsorted(need_o, idx)]  # noqa: E731
        pools = {"G": ne.Pool(Z[st], xy[st]), "B": ne.Pool(Z[Bi], xy[Bi])}
        if use_adj:
            pools["A"] = ne.Pool(Zo(ia_pool), R.xyo[ia_pool])
        if R.use_inv and len(cn) >= k:
            pools["I"] = ne.Pool(Z[cn], xy[cn])
        GF = G[far[G]]                                    # simpler score: all untransformed > old_km vs converted
        p0 = ne.Pool(Z[GF], xy[GF])

        def score(Zq, xyq):
            r = ne.knn_many(pools, Zq, xyq, k, (excl,))
            v = s1.combine([s1.dor(r[("G", excl)], r[(n, excl)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])
            r0 = ne.knn_many({"G0": p0, "B": pools["B"]}, Zq, xyq, k, (excl,))
            return v, s1.dor(r0[("G0", excl)], r0[("B", excl)])

        for name, m in (("nat", R.nat_probe), ("crop", R.crop), ("built", R.built),
                        ("inv", R.core if R.use_inv else None)):
            if m is None:
                continue
            q = np.flatnonzero(m & (fold == f))
            if len(q):
                v, b0 = score(Z[q], xy[q])
                a = acc[name]
                a["s"].append(v), a["b"].append(b0), a["w"].append(R.wt[q]), a["xy"].append(xy[q])
        if len(ia_probe) and use_adj:
            v, b0 = score(Zo(ia_probe), R.xyo[ia_probe])
            a = acc["adj"]
            a["s"].append(v), a["b"].append(b0), a["w"].append(np.ones(len(v))), a["xy"].append(R.xyo[ia_probe])
    c = {n: {x: (np.concatenate(v) if v else np.zeros((0, 2)) if x == "xy" else np.array([])) for x, v in a.items()}
         for n, a in acc.items()}
    return c


def summarise(c, b):
    nat = c["nat"]
    auc = s1.auc
    out = {"bioregion": int(b)}

    def part(neg, key="s", weighted=True):
        y = np.r_[np.ones(len(nat[key]), bool), np.zeros(len(neg[key]), bool)]
        s = np.r_[nat[key], neg[key]]
        w = np.r_[nat["w"], neg["w"]] if weighted else np.ones(len(s))
        return (y, s, w, cells(np.r_[nat["xy"], neg["xy"]]))

    rng = lambda: np.random.default_rng(shared.SEED)  # noqa: E731
    a_crop = auc(nat["s"], c["crop"]["s"], nat["w"], c["crop"]["w"])
    enough_b = np.isfinite(c["built"]["s"]).sum() >= s1.MIN_BUILT
    a_built = auc(nat["s"], c["built"]["s"], nat["w"], c["built"]["w"]) if enough_b else np.nan
    a_tr = np.nanmean([a_crop, a_built]) if np.isfinite([a_crop, a_built]).any() else np.nan
    out.update(auc_crop=a_crop, auc_crop_ci=boot([part(c["crop"])], rng()) if np.isfinite(a_crop) else (np.nan, np.nan),
               base_crop=auc(nat["b"], c["crop"]["b"], nat["w"], c["crop"]["w"]),
               base_crop_ci=boot([part(c["crop"], "b")], rng()) if len(nat["b"]) else (np.nan, np.nan),
               auc_built=a_built, auc_tr=a_tr,
               auc_tr_ci=boot([part(c["crop"])] + ([part(c["built"])] if enough_b else []), rng())
               if np.isfinite(a_tr) else (np.nan, np.nan))
    a_iw = auc(nat["s"], c["inv"]["s"], nat["w"], c["inv"]["w"])
    out.update(auc_inv_w=a_iw, auc_inv=auc(nat["s"], c["inv"]["s"]),
               auc_inv_w_ci=boot([part(c["inv"])], rng()) if np.isfinite(a_iw) else (np.nan, np.nan))
    a_adj = auc(nat["s"], c["adj"]["s"])
    out.update(auc_adj=a_adj,
               auc_adj_ci=boot([part(c["adj"], weighted=False)], rng()) if np.isfinite(a_adj) else (np.nan, np.nan),
               n_natural=int(np.isfinite(nat["s"]).sum()), n_crop=int(np.isfinite(c["crop"]["s"]).sum()),
               n_built=int(np.isfinite(c["built"]["s"]).sum()), n_inv=int(np.isfinite(c["inv"]["s"]).sum()),
               n_adj=int(np.isfinite(c["adj"]["s"]).sum()))
    return out


def clean(x):
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (float, np.floating)):
        return None if not np.isfinite(x) else float(x)
    return x


def main():
    rep = json.loads((RUN / "report.json").read_text())
    ref = rep["pooled_outer"]["nested"]["per_bioregion"]
    C = ne.Ctx()
    rows, dep = [], []
    for fd in rep["folds"]:
        P = {**s1.DEPLOYED, **fd["nested"]["params"], "excl_km": 3.0}
        for b in fd["outer_bioregions"]:
            R = C.R[b]
            if not R.ok:
                continue
            r = summarise(region(C, R, P), b)
            r.update(outer_fold=fd["fold"], params=P)
            for key in ("auc_tr", "auc_inv_w", "auc_adj"):           # reproduces the reported outer values
                a, e = r[key], ref[str(b)][key]
                assert (e is None and not np.isfinite(a)) or (e is not None and abs(a - e) < 1e-6), (b, key, a, e)
            rows.append(r)
            print(f"{b:>3} f{fd['fold']}: crop {r['auc_crop']:.3f} {np.round(r['auc_crop_ci'], 3)} base "
                  f"{r['base_crop']:.3f} tr {r['auc_tr']:.3f} inv_w {r['auc_inv_w']:.3f} adj {r['auc_adj']:.3f}",
                  flush=True)
            if "--deployed" in sys.argv:
                Pd = {**s1.DEPLOYED, **f5.P, "thr": False}
                d = summarise(region(C, R, Pd), b)
                d.update(outer_fold=None, params=Pd)
                dep.append(d)
    med = lambda L, c: float(np.nanmedian([r[c] for r in L if r[c] is not None and np.isfinite(r[c])]))  # noqa: E731
    keys = ("auc_crop", "base_crop", "auc_tr", "auc_inv_w", "auc_inv", "auc_adj")
    summ = {"nested": {c: med(rows, c) for c in keys}}
    summ["nested"]["n_crop"] = int(sum(np.isfinite(r["auc_crop"]) for r in rows))
    summ["nested"]["n_inv"] = int(sum(np.isfinite(r["auc_inv_w"]) for r in rows))
    summ["reported_outer_medians"] = {c: rep["pooled_outer"]["nested"][c] for c in ("auc_tr", "auc_inv", "auc_adj")}
    if dep:
        summ["deployed_all_data"] = {c: med(dep, c) for c in keys}
    out = {"note": __doc__.splitlines()[0], "summary": summ, "nested": clean(rows), "deployed_all_data": clean(dep)}
    (RUN / "fig5a_nested_outer.json").write_text(json.dumps(out, indent=1, default=float))
    flat = []
    for tag, L in (("nested", rows), ("deployed", dep)):
        for r in L:
            q = {k: v for k, v in r.items() if k != "params"}
            for k in [k for k in q if k.endswith("_ci")]:
                q[k + "_lo"], q[k + "_hi"] = q.pop(k)
            flat.append({"setting": tag, **q})
    pd.DataFrame(flat).to_parquet(RUN / "fig5a_nested_outer.parquet", index=False)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    main()
