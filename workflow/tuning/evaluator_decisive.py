"""Evaluator layer that adds the DECISIVE SHARE to evaluator_fast.py (share of points whose DoR interval is clear).

Everything evaluator_fast.py returns is computed by the same code (region() below is evaluator_fast.region line for
line, with one block added after the scores of each fold; the added block draws only from its own seeded generators),
so the four existing objectives are unchanged. evaluator_fast.py itself is not modified.

Decisive share (per bioregion, out of fold; key "dec"): the share of query points whose DoR 95% interval lies
clear of the bioregion's class threshold (lo > thr or hi < thr), i.e. points that are NOT "indeterminate".
  * Query points: up to NQ_NAT = 150 untransformed near-natural probes (a seeded subsample of the probes; each is
    scored in its own k-NNDM fold, with pools from the other folds, as the AUC probes) and up to NQ_OLD = 150
    old-field sample points ("unlabelled"; never in a pool; each assigned at random to one fold and scored
    with that fold's pools). Points whose interval is not finite are left out of the share.
  * Interval: as deployed (workflow/scoring/score_oldfields.py): every reference pool of the fold (stable
    references, converted, adjacent, invaded) resampled with replacement, B = N_BOOT = 100 draws (Poisson(1)
    multiplicities), the DoR recomputed per draw with the same k, exclusion and aggregation;
    interval = [dor + q2.5(boot - dor0), dor + q97.5(boot - dor0)], dor = the exact score of evaluator_fast.region,
    dor0 = the same score from the candidate lists used for the draws (equal up to float rounding). The deployed
    maps pool the offsets per 1 km cell; here every query point has its own interval (per point, not per cell).
    Draws use the min(400, 2k + 50) most similar references of each pool beyond the exclusion radius.
  * Threshold: out of fold, Youden's J (as workflow/scoring/score_oldfields.py) between the held-out near-natural
    probes that meet the stable-reference rule of their fold (iav <= the fold's cropland cut quantile, beyond the
    old-field buffer, not invaded when no_inv_ref) and the held-out converted points (cropland + built-up), as
    deployed but on out-of-fold scores. Fewer than 10 of either -> threshold NaN -> "dec" None for that bioregion.
  Also returned: dec_nat, dec_old (the two query sets separately), half_med (median half-width), thr_dec,
  n_dec (points in the share). "dec_seed" in a setting (default 0) offsets the bootstrap seeds (noise check).
Inputs: as evaluator_fast.py.
Outputs: a JSON result on stdout ("RESULT {...}"); with --serve, one result per JSON line read from stdin.
Run: pixi run python workflow/tuning/evaluator_decisive.py '{"k": 35}'     or     ... --serve
Imported by evaluator.py.
"""
from __future__ import annotations

import json
import sys
import time
import traceback
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluator_fast as nf  # noqa: E402
from evaluator_fast import (Ctx, Pool, knn_many, geo_knn_km, whitener, wrows, plots_J, thr_shift,  # noqa: E402
                              DIST_MAX, s1, shared, combine, dor, auc)

NQ_NAT, NQ_OLD, N_BOOT, L_CAND = 150, 150, 100, 400


def youden(s, y):
    """score_oldfields.youden."""
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    o = np.argsort(-s)
    tpr = np.cumsum(y[o]) / y.sum()
    fpr = np.cumsum(~y[o]) / (~y).sum()
    so = s[o]
    end = np.r_[so[1:] != so[:-1], True]
    j = int(np.argmax(np.where(end, tpr - fpr, -np.inf)))
    return float(so[j])


def dec_queries(R):
    """Seeded, setting-independent query sets of a bioregion: (nat mask, old-field rows, old-field folds)."""
    if not hasattr(R, "_dec_q"):
        gi = np.flatnonzero(R.nat_probe)
        nat = np.zeros(len(R.rows), bool)
        nat[gi if len(gi) <= NQ_NAT else np.random.default_rng([shared.SEED, R.b, 21]).choice(gi, NQ_NAT, replace=False)] = True
        oi = np.flatnonzero(R.aband)
        if len(oi) > NQ_OLD:
            oi = np.sort(np.random.default_rng([shared.SEED, R.b, 22]).choice(oi, NQ_OLD, replace=False))
        of = np.random.default_rng([shared.SEED, R.b, 23]).integers(0, R.fr_k, len(oi))
        R._dec_q = (nat, oi, of)
    return R._dec_q


def cand(p, Zq, xyq, excl, k):
    """Distances (1 - similarity) and pool indices of each query's L = min(L_CAND, 2k + 50) most similar
    references; excluded references (within excl) get D = inf (multiplicity 0 in the draws). A draw needs k
    copies among the L candidates: Poisson(1) counts over 2k + 50 rows fall short of k with negligible
    probability (more than 7 standard deviations below their mean at k = 5, more at larger k)."""
    S = np.ascontiguousarray(Zq, np.float32) @ p.ZrT
    if excl > 0:
        ex = cKDTree(xyq).sparse_distance_matrix(p.tr, excl, output_type="ndarray")
        if len(ex):
            S[ex["i"], ex["j"]] = -np.inf
    L = min(L_CAND, 2 * k + 50, S.shape[1])
    I = np.argpartition(-S, L - 1, axis=1)[:, :L]
    D = 1.0 - np.take_along_axis(S, I, 1).astype(np.float64)
    o = np.argsort(D, 1)
    return np.take_along_axis(D, o, 1), np.take_along_axis(I, o, 1)


def topk(D, I, k, mult=None):
    """Mean of the k smallest distances; with mult (B, n_pool) the bootstrap version -> (B, nq)."""
    fin = np.isfinite(D)
    if mult is None:
        Dk = D[:, :k]
        return np.where(fin[:, :k].all(1), Dk.mean(1) if k <= D.shape[1] else np.nan, np.nan)
    M = mult[:, I] * fin[None].astype(np.int32)
    prev = np.cumsum(M, 2) - M
    take = np.minimum(M, np.clip(k - prev, 0, None))
    s = (take * np.where(fin, D, 0.0)[None]).sum(2)
    return np.where(take.sum(2) >= k, s / k, np.nan)


def boot_interval(pools, Zq, xyq, k, excl, agg_t, rng):
    """(dor0, lo_shift, hi_shift) per query: point DoR from the candidate lists and the 2.5 / 97.5 % quantiles of
    (bootstrap DoR - dor0), every pool resampled (multiplicities drawn only for candidate rows: iid, same law)."""
    pt, bt = {}, {}
    for n, p in pools.items():
        D, I = cand(p, Zq, xyq, excl, k)
        u, inv = np.unique(I, return_inverse=True)
        mu = rng.poisson(1.0, (N_BOOT, len(u))).astype(np.int32)
        pt[n] = topk(D, I, k)
        bt[n] = topk(D, inv.reshape(I.shape), k, mu)
    bad = [n for n in ("B", "A", "I") if n in pools]
    d0 = combine([dor(pt["G"], pt[n]) for n in bad], agg_t)
    db = combine([dor(bt["G"], bt[n]) for n in bad], agg_t)          # (B, nq)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanquantile(db - d0[None], [0.025, 0.975], axis=0)
    return d0, lo, hi


# --------------------------------------------------------------------------- evaluator_fast.region + the decisive block
def region(C, R, P):
    Y = C.Y[2022]
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    far = s1.far_rule(R.d_old, P["old_km"])
    if P.get("no_inv_ref"):                 # mapped invaded points are never references
        far = far & ~R.inv_any
    fold, xy, iav = R.fold, R.xy, R.iav
    acc = {x: [] for x in ("nat", "nat_w", "crop", "crop_w", "built", "built_w", "inv", "inv_w", "adj")}
    n_st = []
    dist = {x: [] for x in ("G", "bad", "B", "A", "I")}     # per natural probe: median km to its k references
    dq_nat, dq_old, dq_of = dec_queries(R)                   # decisive share (added)
    dacc = {x: [] for x in ("thr_s", "thr_y", "dor", "lo", "hi", "is_old")}
    dseed = int(P.get("dec_seed", 0))
    for f in range(R.fr_k):
        w = whitener(R.stats[f], float(P["shrink"]))
        Z = wrows(R.Xu, w)                  # all rows of the bioregion, as the reference (same BLAS blocking)
        ia_probe = R.ia_probe[f]
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([shared.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(R.good & (fold != f))
        cutv = np.nanquantile(iav[R.crop & (fold != f)], P["cut"])
        st = G[(iav[G] <= cutv) & far[G]]
        n_st.append(len(st))
        if len(st) < max(s1.MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        cn = np.flatnonzero(R.core & (fold != f))
        use_adj = len(ia_pool) >= k
        need_o = np.union1d(ia_pool, ia_probe) if use_adj else ia_pool[:0]
        Zo_rows = wrows(Y.Xu[R.oth[need_o]], w) if len(need_o) else None
        Zo = lambda idx: Zo_rows[np.searchsorted(need_o, idx)]  # noqa: E731  (need_o is sorted)
        pG, pB = Pool(Z[st], xy[st]), Pool(Z[Bi], xy[Bi])          # trees and transposes built once per fold
        pA = Pool(Zo(ia_pool), R.xyo[ia_pool]) if use_adj else None
        pI = Pool(Z[cn], xy[cn]) if R.use_inv and len(cn) >= k else None

        pools = {n: p for n, p in (("G", pG), ("B", pB), ("A", pA), ("I", pI)) if p is not None}

        def score(Zq, xyq):
            r = knn_many(pools, Zq, xyq, k, (excl,))
            mG = r[("G", excl)]
            return combine([dor(mG, r[(n, excl)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])

        for name, m in (("nat", R.nat_probe), ("crop", R.crop), ("built", R.built), ("inv", R.core if R.use_inv else None)):
            if m is None:
                continue
            q = np.flatnonzero(m & (fold == f))
            if len(q):
                sc = score(Z[q], xy[q])
                acc[name].append(sc)
                if name in ("nat", "crop", "built", "inv"):
                    acc[f"{name}_w"].append(R.wt[q])
                if name == "nat":                                   # threshold positives (added)
                    dacc["thr_s"].append(sc)
                    dacc["thr_y"].append((iav[q] <= cutv) & far[q])
                elif name in ("crop", "built"):                     # threshold negatives (added)
                    dacc["thr_s"].append(sc)
                    dacc["thr_y"].append(np.zeros(len(q), bool))
        if len(ia_probe) and use_adj:
            acc["adj"].append(score(Zo(ia_probe), R.xyo[ia_probe]))
        # ---- decisive share: per-point bootstrap intervals of this fold's query points (added)
        qd = np.r_[np.flatnonzero(dq_nat & (fold == f)), dq_old[dq_of == f]].astype(int)
        if len(qd):
            d_ex = score(Z[qd], xy[qd])
            _, lo, hi = boot_interval(pools, Z[qd], xy[qd], k, excl, P["agg_t"],
                                      np.random.default_rng([shared.SEED, int(R.b), f, 24, dseed]))
            dacc["dor"].append(d_ex)
            dacc["lo"].append(d_ex + lo)
            dacc["hi"].append(d_ex + hi)
            dacc["is_old"].append(np.r_[np.zeros(int((dq_nat & (fold == f)).sum()), bool), np.ones(int((dq_of == f).sum()), bool)])
        if P.get("dist", True):
            qn = np.flatnonzero(R.nat_probe & (fold == f))
            if len(qn) > DIST_MAX:
                qn = np.sort(np.random.default_rng([shared.SEED, int(R.b), f, 7]).choice(qn, DIST_MAX, replace=False))
            if len(qn):
                dd = {n: geo_knn_km(p, Z[qn], xy[qn], k, excl) for n, p in pools.items()}
                with np.errstate(all="ignore"), warnings.catch_warnings():
                    warnings.simplefilter("ignore", RuntimeWarning)
                    for n, d in dd.items():
                        dist[n].append(np.nanmedian(d, 1))
                    bad = [dd[n] for n in ("B", "A", "I") if n in dd]
                    dist["bad"].append(np.nanmedian(np.concatenate(bad, 1), 1))
    c = {x: (np.concatenate(v) if v else np.array([])) for x, v in acc.items()}
    dm = {}
    for n, v in dist.items():
        v = np.concatenate(v) if v else np.array([])
        v = v[np.isfinite(v)]
        dm[n] = float(np.median(v)) if len(v) else np.nan
    a_crop = auc(c["nat"], c["crop"], c["nat_w"], c["crop_w"])
    enough_b = np.isfinite(c["built"]).sum() >= s1.MIN_BUILT
    a_built = auc(c["nat"], c["built"], c["nat_w"], c["built_w"]) if enough_b else np.nan
    a_tr = np.nanmean([a_crop, a_built]) if np.isfinite([a_crop, a_built]).any() else np.nan
    out = {"bioregion": int(R.b), "auc_crop": a_crop, "auc_built": a_built, "auc_tr": a_tr,
           "auc_built_unw": auc(c["nat"], c["built"]) if enough_b else np.nan,
           "auc_inv": auc(c["nat"], c["inv"]), "auc_adj": auc(c["nat"], c["adj"]),
           "auc_inv_w": auc(c["nat"], c["inv"], c["nat_w"], c["inv_w"]),
           "auc_crop_unw": auc(c["nat"], c["crop"]),
           "nat_scored": float(np.isfinite(c["nat"]).mean()) if len(c["nat"]) else 0.0,
           "n_stable_min": int(min(n_st)) if n_st else 0, "n_built": int(np.isfinite(c["built"]).sum()),
           "d_good_km": dm["G"], "d_bad_km": dm["bad"], "d_conv_km": dm["B"], "d_adj_km": dm["A"],
           "d_inv_km": dm["I"]}
    out.update(decisive(dacc))
    return out


def decisive(dacc):
    nan = {"dec": np.nan, "dec_nat": np.nan, "dec_old": np.nan, "half_med": np.nan, "thr_dec": np.nan, "n_dec": 0}
    if not dacc["dor"] or not dacc["thr_s"]:
        return nan
    thr = youden(np.concatenate(dacc["thr_s"]).astype(np.float64), np.concatenate(dacc["thr_y"]))
    lo, hi = np.concatenate(dacc["lo"]), np.concatenate(dacc["hi"])
    old = np.concatenate(dacc["is_old"])
    ok = np.isfinite(lo) & np.isfinite(hi)
    if not np.isfinite(thr) or ok.sum() < 10:
        return nan | {"thr_dec": thr}
    clear = (lo > thr) | (hi < thr)
    sh = lambda m: float(clear[ok & m].mean()) if (ok & m).sum() >= 5 else np.nan  # noqa: E731
    return {"dec": float(clear[ok].mean()), "dec_nat": sh(~old), "dec_old": sh(old),
            "half_med": float(np.median((hi - lo)[ok]) / 2), "thr_dec": thr, "n_dec": int(ok.sum())}


def evaluate(P, C=None, regions=None):
    """evaluator_fast.evaluate with this file's region()."""
    t0 = time.time()
    C = C or Ctx()
    P = {**s1.DEPLOYED, **P, "excl_km": 3.0}
    pj = plots_J(C, P, C.ns["plot_pairs"])
    rows = []
    for b in (regions or s1.REGIONS):
        R = C.R[b]
        if not R.ok:
            continue
        r = region(C, R, P)
        if r:
            r["thr_shift"] = thr_shift(C, b, P) if P.get("thr", True) else None
            rows.append(r)
    R = pd.DataFrame(rows)
    return {"params": P, "plots": pj, "regions": R.replace({np.nan: None}).to_dict("records"),
            "seconds": round(time.time() - t0, 1)}


def serve():
    C = Ctx()
    print(f"READY {C.seconds}", flush=True)
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        if line == "QUIT":
            break
        p = json.loads(line)
        try:
            res = evaluate(p, C)
        except Exception:
            res = {"params": p, "error": traceback.format_exc()[-2000:]}
        print("RESULT " + json.dumps(res, default=float), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve()
    else:
        arg = sys.argv[1] if len(sys.argv) > 1 else "{}"
        print("RESULT " + json.dumps(evaluate(json.loads(arg)), default=float))
