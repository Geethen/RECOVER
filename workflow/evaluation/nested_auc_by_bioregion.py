"""Per-bioregion NESTED outer-fold AUCs for Fig. 7a (old Fig. 5a), 2026-11-22, deployed setting v3_k25.

As tuning/nested_auc_outer.py (runs/nested_crit1), now for runs/nested_v3 with the 2026-11-22 selection rule (invaded
AUC + decisive share, each range-scaled, summed; tuning/select_setting_invaded_decisive.py): each bioregion is scored with the setting
its outer fold picked without it (runs/nested_v3/invdec_rule.json folds[i].params), with the v3 evaluator's pools
(nested_eval_v3.region: power mean p, ground-candidate rule geo_s, pools and built-up AUC >= 35 points).
Same outputs and bootstrap as tuning/nested_auc_outer.py (cropland AUC + simpler score, transformed, invaded, adjacent,
95% 10 km cell bootstrap, 300 draws). Check: auc_tr / auc_inv_w / auc_adj equal invdec_rule.json per_bioregion.
--deployed also scores the deployed all-data setting (scorer.CONFIGS["v3_k25"]).
Output: runs/nested_v3/fig5a_nested_outer.json (+ .parquet)
Run (from condition_sa): env PYTHONIOENCODING=utf-8 pixi run --as-is python workflow/evaluation/nested_auc_by_bioregion.py [--deployed]
"""
import paths
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(paths.WORKFLOW / "tuning"))
import evaluator as n3            # noqa: E402
import nested_auc_outer as fo        # noqa: E402

lib, s1 = n3.lib, n3.s1
RUN = Path(__file__).resolve().parent / "runs" / "nested_v3"
DEP = {"k": 25, "shrink": 0.625, "cut": 0.05, "old_km": 2.0, "p": -10.0, "adj_km": 28.5, "geo_s": 1.0}


def region(C, R, P):
    Y = C.Y[n3.YEAR]
    MIN_STABLE, MIN_NIAPS, _ = n3.SIZES["new"]
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    far = s1.far_rule(R.d_old, P["old_km"])
    far_ref = far & ~R.inv_any
    use_inv = int(R.core.sum()) >= MIN_NIAPS
    fold, xy, iav = R.fold, R.xy, R.iav
    acc = {n: {"s": [], "w": [], "xy": [], "b": []} for n in ("nat", "crop", "built", "inv", "adj")}
    for f in range(R.fr_k):
        w = n3.whitener(R.stats[f], float(P["shrink"]))
        Z = n3.wrows(R.Xu, w)
        ia_probe = R.ia_probe[f]
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([shared.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(R.good & (fold != f))
        cutv = np.nanquantile(iav[R.crop & (fold != f)], P["cut"])
        st = G[(iav[G] <= cutv) & far_ref[G]]
        if len(st) < max(MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        cn = np.flatnonzero(R.core & (fold != f))
        use_adj = len(ia_pool) >= k
        need_o = np.union1d(ia_pool, ia_probe) if use_adj else ia_pool[:0]
        Zo_rows = n3.wrows(Y.Xu[R.oth[need_o]], w) if len(need_o) else None
        Zo = lambda idx: Zo_rows[np.searchsorted(need_o, idx)]  # noqa: E731
        pG, pB = n3.Pool(Z[st], xy[st]), n3.Pool(Z[Bi], xy[Bi])
        pA = n3.Pool(Zo(ia_pool), R.xyo[ia_pool]) if use_adj else None
        pI = n3.Pool(Z[cn], xy[cn]) if use_inv and len(cn) >= k else None
        pools = {n: p for n, p in (("G", pG), ("B", pB), ("A", pA), ("I", pI)) if p is not None}
        GF = G[far[G]]                                    # simpler score: all untransformed > old_km vs converted
        p0 = n3.Pool(Z[GF], xy[GF])

        def score(Zq, xyq):
            r = n3.means(pools, Zq, xyq, k, excl, P)
            v = n3.combine_p([n3.dor(r["G"], r[n]) for n in ("B", "A", "I") if n in pools], P["p"])
            r0 = n3.knn_many({"G0": p0, "B": pools["B"]}, Zq, xyq, k, (excl,))
            return v, n3.dor(r0[("G0", excl)], r0[("B", excl)])

        for name, m in (("nat", R.nat_probe), ("crop", R.crop), ("built", R.built), ("inv", R.core if use_inv else None)):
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
    return {n: {x: (np.concatenate(v) if v else np.zeros((0, 2)) if x == "xy" else np.array([])) for x, v in a.items()}
            for n, a in acc.items()}


def main():
    s1.MIN_BUILT = n3.SIZES["new"][2]                     # built-up AUC needs >= 35 points (fo.summarise reads it)
    rule = json.loads((RUN / "invdec_rule.json").read_text())
    sp = json.loads(n3.SPLIT.read_text())
    ref = {r["bioregion"]: r for r in rule["per_bioregion"]}
    C = n3.Ctx()
    rows, dep = [], []
    for fd in rule["folds"]:
        P = {**fd["params"], "excl_km": 3.0}
        for b in sp["bioregion_groups"][fd["fold"]]:
            R = C.R[b]
            if not R.ok:
                continue
            r = fo.summarise(region(C, R, P), b)
            r.update(outer_fold=fd["fold"], params=P)
            for key in ("auc_tr", "auc_inv_w", "auc_adj"):
                a, e = r[key], ref[b][key]
                assert (e is None and not np.isfinite(a)) or (e is not None and abs(a - e) < 1e-6), (b, key, a, e)
            rows.append(r)
            print(f"{b:>3} f{fd['fold']}: crop {r['auc_crop']:.3f} {np.round(r['auc_crop_ci'], 3)} base "
                  f"{r['base_crop']:.3f} tr {r['auc_tr']:.3f} inv_w {r['auc_inv_w']:.3f} adj {r['auc_adj']:.3f}",
                  flush=True)
            if "--deployed" in sys.argv:
                d = fo.summarise(region(C, R, {**DEP, "excl_km": 3.0}), b)
                d.update(outer_fold=None, params=DEP)
                dep.append(d)
    med = lambda L, c: float(np.nanmedian([r[c] for r in L if r[c] is not None and np.isfinite(r[c])]))  # noqa: E731
    keys = ("auc_crop", "base_crop", "auc_tr", "auc_inv_w", "auc_inv", "auc_adj")
    summ = {"nested": {c: med(rows, c) for c in keys}}
    summ["nested"]["n_crop"] = int(sum(np.isfinite(r["auc_crop"]) for r in rows))
    summ["nested"]["n_inv"] = int(sum(np.isfinite(r["auc_inv_w"]) for r in rows))
    summ["rule_pooled_outer"] = rule["pooled_outer"]
    if dep:
        summ["deployed_all_data"] = {c: med(dep, c) for c in keys}
        summ["deployed_all_data"]["n_inv"] = int(sum(np.isfinite(r["auc_inv_w"]) for r in dep))
    out = {"note": __doc__.splitlines()[0], "summary": summ, "nested": fo.clean(rows), "deployed_all_data": fo.clean(dep)}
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
