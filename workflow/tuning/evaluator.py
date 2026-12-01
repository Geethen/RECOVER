"""Final evaluator of the nested search: scores one candidate setting on all bioregions and on the field plots.

Extends evaluator_decisive.py (which extends evaluator_fast.py, evaluator_base.py and stage1_bioregion.py). One call
evaluates one setting (k, whitener shrinkage, stability cut, old-field buffer, power-mean exponent p, adjacent-land
distance, neighbour rule geo_s) and returns, per bioregion, the AUCs of untransformed (near-natural) points against
cropland, built-up land, invaded land and adjacent land, the decisive share and neighbour distances, plus the plot
J on every outer/inner plot-fold split. The search (nested_search.py) reads the inner part while it optimises an
outer fold and the outer part only after that fold's setting is chosen.

What this layer changes relative to evaluator_decisive.py:
  1. 2022 only: one national sample (2022); plot J and plots_scored come from 2022 (keys J_<part>_2022,
     Jw_<part>_2022, plots_scored_2022).
  2. Bioregions: stage1_bioregion.REGIONS without 76 (West Coast Renosterveld, in scorer.SKIP).
  3. "reportable" per bioregion (independent of the setting): the bioregion is not in scorer.SKIP and its full 2022
     sample holds >= 35 stable reference points under the deployed rules (untransformed "good" points with
     iav <= the 5% quantile of its cropland iav, farther than 3 km from every old field, not invaded:
     niaps_frac3 = 0). The search applies the coverage constraint nat_scored >= 0.95 only to these bioregions.
     "n_ref_deployed" gives the count.
  4. The per-pool DoRs (contrast pools) are combined by a power mean with exponent "p" (combine_p; p = 1 arithmetic
     mean, p = 0 geometric mean, p -> -inf minimum; the search uses -10..1). Same formula as
     stage1_bioregion.combine (agg_t = t <-> p = 1 - 51 (1 - t)), so p = 1 gives the same values as agg_t = 1.
  5. Minimum pool sizes of 35 (MIN_STABLE, MIN_NIAPS, MIN_BUILT; the earlier layers use 25, 25, 20): the stable pool
     of a fold is used only with >= max(35, k) points, the invaded pool enters only with >= 35 core points (and,
     in the folds, >= k), and the built-up AUC needs >= 35 scored built-up points. "min_sizes": "old" restores
     25 / 25 / 20 (for tests only).
  6. Neighbour rule "geo_s" in [0, 1] for the stable reference pool (G) and the converted pool (B): each query
     takes the n ground-nearest pool points beyond the 3 km exclusion, then the k most similar of these in
     embedding space, with n = round(k (N / k) ** geo_s), N = pool size (so the log of n / k is linear in
     geo_s). geo_s = 0: the k ground-nearest points (pure ground neighbours); geo_s = 1 (or n >= N): every pool
     point is a candidate, i.e. exactly the embedding k-NN of evaluator_decisive.py. Adjacent and invaded pools
     keep the embedding k-NN. The rule is used wherever the score is used: fold pools (AUC probes, decisive share
     and its threshold), the neighbour distances, and the full-data bioregion-20 model for the plots.
     Bootstrap (decisive share) with the same rule: in each draw the pool is resampled (Poisson(1) copies);
     for n <= N_EXACT = 2000 the n ground-nearest COPIES beyond 3 km are taken in ground order, then the k most
     similar copies among them (exact); for n > 2000 the eligible points are the n ground-nearest of the
     original pool and the draw takes the k most similar copies among them (the boundary of a set of > 2000
     points moves by a few points per draw, which cannot change a mean over the k <= 100 most similar).
     Speed-ups that do not change the rule: the ground mask uses float32 squared distances from centred
     coordinates (a few metres of error at the 3 km edge); the exact draws search the 3k + 60 most similar
     candidates first and redo a query on all candidates when a draw finds fewer than k included copies there.
Everything else (folds, whitener, stability cut, old-field buffer, adjacent selection, 3 km exclusion, TWCV
weights, AUCs, decisive share with B = 100 and 150 + 150 query points, out-of-fold Youden threshold) is as in
evaluator_decisive.py.
Inputs: data/points/points.parquet, data/points/emb_2022.parquet, results/tuning/plot_twcv_weights.parquet
(twcv_weights.py), workflow/tuning/nested_split_v3.json (fixed outer-fold split).
Outputs: a JSON result on stdout ("RESULT {...}"); with --serve, one result per JSON line read from stdin.
Run: pixi run python workflow/tuning/evaluator.py '{"k": 35}'     or     ... --serve
Imported by nested_search.py (which runs it as a --serve subprocess in the main environment).
"""
from __future__ import annotations

import paths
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
import evaluator_decisive as nd  # noqa: E402
from evaluator_fast import (Year, Region, Pool, knn_many, whitener, wrows, cov_stats, DIST_MAX,  # noqa: E402
                              s1, shared, dor, auc, scorer, unit_rows, EMB)

REGIONS = [b for b in s1.REGIONS if b != 76]
SPLIT = HERE / "nested_split_v3.json"
SIZES = {"new": (35, 35, 35), "old": (25, 25, 20)}      # MIN_STABLE, MIN_NIAPS, MIN_BUILT
REPORT_MIN, REPORT_CUT, REPORT_OLD_KM = 35, 0.05, 3.0
N_EXACT, GCH = 2000, 512
YEAR = 2022


def combine_p(T, p):
    """Power mean of the per-term DoRs with exponent p (same formula as stage1_bioregion.combine)."""
    T = np.stack(T).astype(np.float64)
    if p <= -1000:                                            # sentinel: the minimum
        return np.min(T, axis=0)
    T = np.maximum(T, 1e-9)
    if abs(p) < 1e-9:
        return np.exp(np.mean(np.log(T), axis=0))
    return np.mean(T ** p, axis=0) ** (1.0 / p)


def n_geo(P, k, N):
    """Ground-candidate count of a pool of N points; None = all (pure embedding k-NN)."""
    s = float(P.get("geo_s", 1.0))
    if s >= 1.0 or N <= k:
        return None
    n = int(round(k * (N / k) ** s))
    return None if n >= N else max(n, k)


# --------------------------------------------------------------------------- the ground-candidate rule
def geo_d2(p, xq):
    """Squared ground distances (nq, N), float64, from centred coordinates."""
    xr = p.tr.data
    c = xr.mean(0)
    a, b = xq - c, xr - c
    d2 = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2.0 * (a @ b.T)
    return np.maximum(d2, 0.0)


def geo_mask(p, xq, excl, n):
    """(nq, N) eligible: beyond excl and among the n ground-nearest beyond excl. Squared distances in float32
    from centred coordinates (3x faster than float64; the error is a few m at the 3 km edge)."""
    xr = p.tr.data
    c = xr.mean(0)
    a, b = (xq - c).astype(np.float32), (xr - c).astype(np.float32)
    d2 = a @ (-2.0 * b.T)
    d2 += (a * a).sum(1)[:, None]
    d2 += (b * b).sum(1)[None, :]
    d2[d2 <= np.float32(excl * excl)] = np.inf
    nn = min(n, d2.shape[1])
    kth = np.partition(d2, nn - 1, axis=1)[:, nn - 1]
    m = d2 <= kth[:, None]
    few = ~np.isfinite(kth)                                    # fewer than n beyond excl: all of those
    if few.any():
        m[few] &= np.isfinite(d2[few])
    return m


def geo_knn(p, Zq, xq, k, excl, n):
    """Mean cosine distance to the k most similar among the n ground-nearest beyond excl; NaN if < k remain."""
    out = np.full(len(Zq), np.nan, np.float32)
    if p is None or p.n < k or not len(Zq):
        return out
    Zq = np.ascontiguousarray(Zq, np.float32)
    for s in range(0, len(Zq), GCH):
        q = slice(s, s + GCH)
        S = Zq[q] @ p.ZrT
        m = geo_mask(p, xq[q], excl, n)
        S = np.where(m, S, np.float32(-2.0))
        r = s1._kernels.topk_mean_rows(S, k)
        r[m.sum(1) < k] = np.nan
        out[q] = r
    return out


def means(pools, Zq, xq, k, excl, P):
    """{pool name: k-NN mean} with the geo rule for G and B (embedding k-NN = knn_many where n is None)."""
    emb = {t: p for t, p in pools.items() if t not in ("G", "B") or n_geo(P, k, p.n) is None}
    r = knn_many(emb, Zq, xq, k, (excl,)) if emb else {}
    out = {t: r[(t, excl)] for t in emb}
    for t in ("G", "B"):
        if t in pools and t not in emb:
            out[t] = geo_knn(pools[t], Zq, xq, k, excl, n_geo(P, k, pools[t].n))
    return out


def geo_knn_km(p, Zq, xq, k, excl, n):
    """evaluator_fast.geo_knn_km with the geo rule (n None -> evaluator_fast.geo_knn_km)."""
    if n is None:
        return nf.geo_knn_km(p, Zq, xq, k, excl)
    out = np.full((len(Zq), k), np.nan)
    if p is None or p.n < k or not len(Zq):
        return out
    Zq = np.ascontiguousarray(Zq, np.float32)
    xr = p.tr.data
    for s in range(0, len(Zq), GCH):
        q = slice(s, s + GCH)
        S = Zq[q] @ p.ZrT
        m = geo_mask(p, xq[q], excl, n)
        S = np.where(m, S, np.float32(-2.0))
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        d = np.linalg.norm(xq[q][:, None, :] - xr[idx], axis=-1) / 1000.0
        d[m.sum(1) < k] = np.nan
        out[q] = d
    return out


# --------------------------------------------------------------------------- bootstrap with the same rule
def boot_means(p, Zq, xq, k, excl, n, rng):
    """(point (nq,), draws (B, nq)) k-NN means of one pool under the neighbour rule (n None = embedding)."""
    B = nd.N_BOOT
    if n is None or n > N_EXACT:
        S = np.ascontiguousarray(Zq, np.float32) @ p.ZrT
        if n is None:
            ex = cKDTree(xq).sparse_distance_matrix(p.tr, excl, output_type="ndarray") if excl > 0 else []
            if len(ex):
                S[ex["i"], ex["j"]] = -np.inf
        else:
            S[~geo_mask(p, xq, excl, n)] = -np.inf
        L = min(nd.L_CAND, 2 * k + 50, S.shape[1])
        I = np.argpartition(-S, L - 1, axis=1)[:, :L]
        D = 1.0 - np.take_along_axis(S, I, 1).astype(np.float64)
        o = np.argsort(D, 1)
        D, I = np.take_along_axis(D, o, 1), np.take_along_axis(I, o, 1)
        u, inv = np.unique(I, return_inverse=True)
        mu = rng.poisson(1.0, (B, len(u))).astype(np.int32)
        return nd.topk(D, I, k), nd.topk(D, inv.reshape(I.shape), k, mu)
    # exact: n ground-nearest COPIES in ground order, then the k most similar copies
    d2 = geo_d2(p, xq)
    d2[d2 <= excl * excl] = np.inf
    nc = int(min(d2.shape[1], n + 5 * np.sqrt(n) + 20))
    G = np.argpartition(d2, nc - 1, axis=1)[:, :nc]
    g = np.take_along_axis(d2, G, 1)
    o = np.argsort(g, 1)
    G, g = np.take_along_axis(G, o, 1), np.take_along_axis(g, o, 1)
    valid = np.isfinite(g)                                    # ground order, beyond excl
    Zr = np.ascontiguousarray(p.ZrT.T)
    sim = np.einsum("qd,qcd->qc", np.asarray(Zq, np.float32), Zr[G]).astype(np.float64)
    D = 1.0 - sim
    u, inv = np.unique(G, return_inverse=True)
    mu = rng.poisson(1.0, (B, len(u))).astype(np.int32)
    M = mu[:, inv.reshape(G.shape)] * valid[None].astype(np.int32)          # (B, nq, nc)
    M0 = valid.astype(np.int32)[None]                                       # point estimate: one copy each

    os_full = np.argsort(D, 1)                                              # by similarity
    Ls = min(nc, 3 * k + 60)

    def pick(M, os_, D):
        prev = np.cumsum(M, 2) - M
        inc = np.minimum(M, np.clip(n - prev, 0, None))                     # the n nearest copies
        inc = np.take_along_axis(inc, np.broadcast_to(os_[None], inc.shape[:2] + (os_.shape[1],)), 2)
        Ds = np.take_along_axis(D, os_, 1)
        prev = np.cumsum(inc, 2) - inc
        take = np.minimum(inc, np.clip(k - prev, 0, None))
        s = (take * Ds[None]).sum(2)
        return np.where(take.sum(2) >= k, s / k, np.nan), inc.sum(2) >= k

    # the k most similar included copies lie among the Ls most similar candidates whenever those hold >= k
    # included copies (then the result is exact); queries where a draw falls short are redone on all candidates
    pt, _ = pick(M0, os_full, D)
    bt, enough = pick(M, os_full[:, :Ls], D)
    redo = np.flatnonzero(~enough.all(0))
    if len(redo):
        bt[:, redo] = pick(M[:, redo], os_full[redo], D[redo])[0]
    return pt[0], bt


def boot_interval(pools, Zq, xq, k, excl, P, rng):
    pt, bt = {}, {}
    for t, p in pools.items():
        n = n_geo(P, k, p.n) if t in ("G", "B") else None
        pt[t], bt[t] = boot_means(p, Zq, xq, k, excl, n, rng)
    bad = [t for t in ("B", "A", "I") if t in pools]
    d0 = combine_p([dor(pt["G"], pt[t]) for t in bad], P["p"])
    db = combine_p([dor(bt["G"], bt[t]) for t in bad], P["p"])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        lo, hi = np.nanquantile(db - d0[None], [0.025, 0.975], axis=0)
    return d0, lo, hi


# --------------------------------------------------------------------------- context (2022 only)
class Ctx:
    def __init__(self):
        t0 = time.time()
        self.Y = {YEAR: Year(YEAR)}
        self.ns = json.loads(SPLIT.read_text())
        self.sp = s1.split()
        Y = self.Y[YEAR]
        self.R = {b: Region(Y, b) for b in REGIONS}
        r20 = np.flatnonzero(Y.bid == 20)
        r20 = r20[(Y.role[r20] == "good") | (Y.role[r20] == "unlabelled")]
        self.full20 = {YEAR: cov_stats(Y.X[r20])}
        self.n_ref = {b: self._n_ref(Y, b) for b in REGIONS}
        pl = pd.read_parquet(paths.POINTS / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
        pl = pl[pl["set"] == "plot"].reset_index(drop=True)
        pl["efg"] = pl["efg"].fillna("NA")
        fmap = dict(zip(self.sp["plot_pids"], self.sp["plot_fold"]))
        pl["hold"] = pl["pid"].map(fmap).isin(self.sp["hold_plot_folds"])
        pw = pd.read_parquet(paths.TUNING / "plot_twcv_weights.parquet")
        assert pw["fold"].tolist() == [fmap[p] for p in pw["pid"]], "plot TWCV weights use other folds"
        wmap = dict(zip(pw["pid"], pw["w"]))
        q = pl.merge(pd.read_parquet(paths.POINTS / f"emb_{YEAR}.parquet"), on="pid", how="inner")
        self.plots = {YEAR: {"Xu": unit_rows(q[EMB].to_numpy(np.float32)), "xy": q[["x", "y"]].to_numpy(),
                             "cls": q["cls"].to_numpy(), "efg": q["efg"].to_numpy(), "hold": q["hold"].to_numpy(),
                             "pf": q["pid"].map(fmap).to_numpy(), "w": q["pid"].map(wmap).to_numpy(float)}}
        Y.X = None
        self.seconds = round(time.time() - t0, 1)

    @staticmethod
    def _n_ref(Y, b):
        """Stable reference points of b's full sample under the deployed rules (reporting rule)."""
        r = np.flatnonzero(Y.bid == b)
        role = Y.role[r]
        crop = Y.crop_flag[r] & (role == "bad")
        if crop.sum() == 0:
            return 0
        st = (role == "good") & (Y.iav[r] <= np.nanquantile(Y.iav[r][crop], REPORT_CUT)) \
            & s1.far_rule(Y.d_old[r], REPORT_OLD_KM) & ~Y.inv_any[r]
        return int(st.sum())

    def reportable(self, b):
        return b not in scorer.SKIP and self.n_ref[b] >= REPORT_MIN


# --------------------------------------------------------------------------- region (as evaluator_decisive.region)
def region(C, R, P):
    Y = C.Y[YEAR]
    MIN_STABLE, MIN_NIAPS, MIN_BUILT = SIZES[P.get("min_sizes", "new")]
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    far = s1.far_rule(R.d_old, P["old_km"])
    if P.get("no_inv_ref"):
        far = far & ~R.inv_any
    use_inv = int(R.core.sum()) >= MIN_NIAPS
    fold, xy, iav = R.fold, R.xy, R.iav
    acc = {x: [] for x in ("nat", "nat_w", "crop", "crop_w", "built", "built_w", "inv", "inv_w", "adj")}
    n_st = []
    dist = {x: [] for x in ("G", "bad", "B", "A", "I")}
    dq_nat, dq_old, dq_of = nd.dec_queries(R)
    dacc = {x: [] for x in ("thr_s", "thr_y", "dor", "lo", "hi", "is_old")}
    dseed = int(P.get("dec_seed", 0))
    for f in range(R.fr_k):
        w = whitener(R.stats[f], float(P["shrink"]))
        Z = wrows(R.Xu, w)
        ia_probe = R.ia_probe[f]
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([shared.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(R.good & (fold != f))
        cutv = np.nanquantile(iav[R.crop & (fold != f)], P["cut"])
        st = G[(iav[G] <= cutv) & far[G]]
        n_st.append(len(st))
        if len(st) < max(MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        cn = np.flatnonzero(R.core & (fold != f))
        use_adj = len(ia_pool) >= k
        need_o = np.union1d(ia_pool, ia_probe) if use_adj else ia_pool[:0]
        Zo_rows = wrows(Y.Xu[R.oth[need_o]], w) if len(need_o) else None
        Zo = lambda idx: Zo_rows[np.searchsorted(need_o, idx)]  # noqa: E731
        pG, pB = Pool(Z[st], xy[st]), Pool(Z[Bi], xy[Bi])
        pA = Pool(Zo(ia_pool), R.xyo[ia_pool]) if use_adj else None
        pI = Pool(Z[cn], xy[cn]) if use_inv and len(cn) >= k else None
        pools = {n: p for n, p in (("G", pG), ("B", pB), ("A", pA), ("I", pI)) if p is not None}

        def score(Zq, xyq):
            r = means(pools, Zq, xyq, k, excl, P)
            return combine_p([dor(r["G"], r[n]) for n in ("B", "A", "I") if n in pools], P["p"])

        for name, m in (("nat", R.nat_probe), ("crop", R.crop), ("built", R.built), ("inv", R.core if use_inv else None)):
            if m is None:
                continue
            q = np.flatnonzero(m & (fold == f))
            if len(q):
                sc = score(Z[q], xy[q])
                acc[name].append(sc)
                acc[f"{name}_w"].append(R.wt[q])
                if name == "nat":
                    dacc["thr_s"].append(sc)
                    dacc["thr_y"].append((iav[q] <= cutv) & far[q])
                elif name in ("crop", "built"):
                    dacc["thr_s"].append(sc)
                    dacc["thr_y"].append(np.zeros(len(q), bool))
        if len(ia_probe) and use_adj:
            acc["adj"].append(score(Zo(ia_probe), R.xyo[ia_probe]))
        qd = np.r_[np.flatnonzero(dq_nat & (fold == f)), dq_old[dq_of == f]].astype(int)
        if len(qd):
            d_ex = score(Z[qd], xy[qd])
            _, lo, hi = boot_interval(pools, Z[qd], xy[qd], k, excl, P,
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
                dd = {n: geo_knn_km(p, Z[qn], xy[qn], k, excl, n_geo(P, k, p.n) if n in ("G", "B") else None)
                      for n, p in pools.items()}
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
    enough_b = np.isfinite(c["built"]).sum() >= MIN_BUILT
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
    out.update(nd.decisive(dacc))
    out["reportable"] = C.reportable(R.b)
    out["n_ref_deployed"] = C.n_ref[R.b]
    return out


# --------------------------------------------------------------------------- plots (bioregion-20 full-data model, 2022)
def plots_J(C, P, pairs):
    MIN_STABLE, MIN_NIAPS, MIN_BUILT = SIZES[P.get("min_sizes", "new")]
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    Y = C.Y[YEAR]
    r = np.flatnonzero(Y.bid == 20)
    role = Y.role[r]
    crop = Y.crop_flag[r] & (role == "bad")
    good, bad = role == "good", role == "bad"
    w = whitener(C.full20[YEAR], float(P["shrink"]))
    iav, xy = Y.iav[r], Y.xy[r]
    st = good & (iav <= np.nanquantile(iav[crop], P["cut"])) & s1.far_rule(Y.d_old[r], P["old_km"])
    if P.get("no_inv_ref"):
        st &= ~Y.inv_any[r]
    core = Y.core[r]
    Z = wrows(Y.Xu[r], w)
    oth = Y.others(20)
    ia = Y.adj_select(20, oth, P["adj_km"], np.random.default_rng([shared.SEED, 20]))
    pools = {"good": (Z[st], xy[st]), "conv": (Z[bad], xy[bad])}
    if len(ia) >= k:
        pools["adj"] = (wrows(Y.Xu[oth[ia]], w), Y.xy[oth[ia]])
    if core.sum() >= MIN_NIAPS:
        pools["niaps"] = (Z[core], xy[core])
    q = C.plots[YEAR]
    Zq, xq = wrows(q["Xu"], w), q["xy"]

    def m(t):
        Zr, xr = pools[t]
        n = n_geo(P, k, len(Zr)) if t in ("good", "conv") else None
        if n is None:
            return s1.knn_mean(Zq, xq, Zr, xr, k, excl)
        return geo_knn(Pool(Zr, xr), Zq, xq, k, excl, n)
    mG = m("good")
    s = combine_p([dor(mG, m(t)) for t in ("conv", "adj", "niaps") if t in pools], P["p"])
    out = {}
    parts = [("search", ~q["hold"]), ("hold", q["hold"])]
    for i, pr in enumerate(pairs):
        parts += [(f"outer_{i}", np.isin(q["pf"], pr)), (f"inner_{i}", ~np.isin(q["pf"], pr))]
    y = YEAR
    for part, msk in parts:
        cls, efg, ss = q["cls"][msk], q["efg"][msk], s[msk]
        v = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
        out[f"J_{part}_{y}"] = float(np.nanmean(v))
        ww = q["w"][msk]
        v = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)], ww[(efg == t) & (cls == a)],
                 ww[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
        out[f"Jw_{part}_{y}"] = float(np.nanmean(v))
    out[f"plots_scored_{y}"] = float(np.isfinite(s).mean())
    out[f"n_stable20_{y}"] = int(st.sum())
    return out


def evaluate(P, C=None, regions=None):
    t0 = time.time()
    C = C or Ctx()
    P = {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "p": -10.0, "adj_km": 10.0, "geo_s": 1.0, **P, "excl_km": 3.0}
    P.pop("agg_t", None)
    pj = plots_J(C, P, C.ns["plot_pairs"])
    rows = []
    for b in (regions or REGIONS):
        R = C.R[b]
        if not R.ok:
            continue
        rows.append(region(C, R, P))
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
