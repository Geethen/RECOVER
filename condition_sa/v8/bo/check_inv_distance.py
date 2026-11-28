"""Is the invaded-AUC gain of the old-field buffer a geography artefact? (Codex review, 2026-11-10)

Out-of-fold scores as nested_eval_fast.region (deployed settings, buffer old_km varied). Invaded and untransformed
test points are compared within bands of distance to the nearest old field (0-1, 1-2, 2-4, 4-8, >8 km): the
untransformed points' TWCV weights are rescaled so that their band shares equal the invaded points' band shares
(same distance distribution), then the weighted AUC is computed. If the buffer gain persists under this
balancing, a cleaner reference pool is the likelier explanation; if it vanishes, the gain comes from where the
test points lie. Paired per-bioregion differences vs 4 km with a bootstrap 95% interval of the median.
Output: runs/check_inv_distance.json. Run: pixi run --as-is python v8/bo/check_inv_distance.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
from nested_eval_fast import Pool, knn_many, whitener, wrows  # noqa: E402
from stage1_eval import lib, combine, dor, auc  # noqa: E402
import stage1_eval as s1  # noqa: E402

DEP = {**s1.DEPLOYED, "k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25, "excl_km": 3.0}
OLD = (0.0, 2.0, 3.0, 4.0)
BANDS = np.array([0, 1000, 2000, 4000, 8000, np.inf])
EXCL = 3000.0


def scores(C, R, P):
    Y = C.Y[2022]
    k = int(P["k"])
    far = s1.far_rule(R.d_old, P["old_km"])
    out = {"nat": [], "inv": []}
    for f in range(R.fr_k):
        w = whitener(R.stats[f], float(P["shrink"]))
        Z = wrows(R.Xu, w)
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([lib.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, R.ia_probe[f])
        G = np.flatnonzero(R.good & (R.fold != f))
        st = G[(R.iav[G] <= np.nanquantile(R.iav[R.crop & (R.fold != f)], P["cut"])) & far[G]]
        if len(st) < max(s1.MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (R.fold != f))
        cn = np.flatnonzero(R.core & (R.fold != f))
        pools = {"G": Pool(Z[st], R.xy[st]), "B": Pool(Z[Bi], R.xy[Bi])}
        if len(ia_pool) >= k:
            pools["A"] = Pool(wrows(Y.Xu[R.oth[ia_pool]], w), R.xyo[ia_pool])
        if len(cn) >= k:
            pools["I"] = Pool(Z[cn], R.xy[cn])
        for g, m in (("nat", R.nat_probe), ("inv", R.core)):
            q = np.flatnonzero(m & (R.fold == f))
            if not len(q):
                continue
            r = knn_many(pools, Z[q], R.xy[q], k, (EXCL,))
            s = combine([dor(r[("G", EXCL)], r[(n, EXCL)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])
            out[g].append(np.c_[s, R.wt[q], R.d_old[q]])
    return {g: np.concatenate(v) if v else np.zeros((0, 3)) for g, v in out.items()}


def balanced_auc(S):
    nat, inv = S["nat"], S["inv"]
    bn, bi = np.digitize(nat[:, 2], BANDS) - 1, np.digitize(inv[:, 2], BANDS) - 1
    wn = nat[:, 1].copy()
    wi = inv[:, 1]
    tgt = np.array([wi[bi == j].sum() for j in range(len(BANDS) - 1)]) / wi.sum()
    for j in range(len(BANDS) - 1):
        m = bn == j
        if m.any() and wn[m].sum() > 0:
            wn[m] *= tgt[j] / wn[m].sum()
        elif tgt[j] > 0:
            pass                                    # no untransformed points in a band the invaded points use
    cover = float(sum(tgt[j] for j in range(len(BANDS) - 1) if (bn == j).any()))
    return auc(nat[:, 0], inv[:, 0], wn, wi), auc(nat[:, 0], inv[:, 0], nat[:, 1], wi), cover


def boot(d, n=2000):
    d = np.asarray([x for x in d if np.isfinite(x)])
    m = np.median(d[np.random.default_rng(3).integers(0, len(d), (n, len(d)))], 1)
    return {"median": float(np.median(d)), "lo": float(np.quantile(m, .025)), "hi": float(np.quantile(m, .975)),
            "share_pos": float(np.mean(d > 0)), "n": int(len(d))}


def main():
    C = nf.Ctx()
    regs = [b for b in s1.REGIONS if C.R[b].ok and C.R[b].use_inv]
    res = {o: {} for o in OLD}
    for o in OLD:
        for b in regs:
            bal, raw, cover = balanced_auc(scores(C, C.R[b], {**DEP, "old_km": o}))
            res[o][b] = {"balanced": bal, "weighted": raw, "band_cover": cover}
        print(o, "median balanced %.3f weighted %.3f" % (np.nanmedian([v["balanced"] for v in res[o].values()]),
                                                         np.nanmedian([v["weighted"] for v in res[o].values()])), flush=True)
    out = {"bands_m": BANDS[:-1].tolist(), "per_buffer": {str(o): {"median_balanced": float(np.nanmedian([v["balanced"] for v in res[o].values()])),
                                                                 "median_weighted": float(np.nanmedian([v["weighted"] for v in res[o].values()]))} for o in OLD},
           "paired_vs_4km": {}, "regions": {str(o): res[o] for o in OLD}}
    for o in OLD:
        if o == 4.0:
            continue
        out["paired_vs_4km"][str(o)] = {kind: boot([res[4.0][b][kind] - res[o][b][kind] for b in regs])
                                        for kind in ("balanced", "weighted")}
        print(f"4 km minus {o} km:", out["paired_vs_4km"][str(o)], flush=True)
    (HERE / "runs" / "check_inv_distance.json").write_text(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()
