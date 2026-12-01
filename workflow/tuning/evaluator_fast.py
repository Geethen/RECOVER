"""Fast evaluator of the nested search: the same results as evaluator_base.py with less work per setting.

Second layer of the evaluator chain. evaluator_base.py (with stage1_bioregion.region / plots_J and
stage2_local.build) is the reference; this file computes the same numbers and differs only in how much is computed
and how often:
  1. Setting-independent work is done once per process and kept (Ctx): the national samples of both
     years as numpy arrays (no pandas in the loops; pandas deep-copied the adjacency dict in N.attrs on every
     filter), the knndm folds and TWCV weights, the adjacent-probe draws, the training plots with their
     embeddings, and the mean and covariance of every whitener fit set. The covariance does not depend on
     `shrink`, so only the shrinkage and the 64 x 64 eigendecomposition are repeated per setting.
  2. Of the other bioregions' near-natural points only the adjacent ones (pool and probes) are whitened. The
     reference whitened all ~220,000 per bioregion and fold to use a few thousand. OpenBLAS sgemm rounds a
     row differently in about 0.1-0.4% of rows when the matrix is a subset (last-bit float32 differences), so
     adjacent-pool distances can differ in the last bit; everything else is whitened exactly as the reference
     (whole bioregion; subsets where the reference used subsets).
  3. Each reference pool's KD-tree and transposed matrix are built once per fold (Pool), not once per probe
     type; the chunks and products are those of stage1_bioregion.knn_mean, so the values are the same bits.
  4. --serve: a persistent worker that reads one JSON setting per stdin line and answers one "RESULT {...}" line,
     so the search pays the start-up (imports, national samples) once per worker.
What this layer adds to the outputs: TWCV-weighted invaded AUC (auc_inv_w, the TWCV weights of the bioregion's
k-NNDM folds) and TWCV-weighted plot J (Jw_<part>_<year>, weights from twcv_weights.py); "no_inv_ref": true
removes mapped invaded points (niaps_frac3 > 0) from the reference pool (fold pools and full-data models);
"thr": false in a setting skips the threshold-shift check (not used as a constraint). The unweighted values
are unchanged, so they can be compared with evaluator_base.py.
Inputs: as evaluator_base.py, plus results/tuning/plot_twcv_weights.parquet and data/points/emb_<year>.parquet.
Outputs: a JSON result on stdout ("RESULT {...}"); with --serve, one result per JSON line read from stdin.
Run: pixi run python workflow/tuning/evaluator_fast.py '{"k": 15}'      or      ... --serve
Imported by evaluator_decisive.py and auc_by_bioregion.py.
"""
from __future__ import annotations

import paths
import json
import sys
import time
import warnings
import traceback
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import evaluator_base as ne  # noqa: E402
import stage1_bioregion as s1  # noqa: E402
import stage2_local as s2  # noqa: E402
from stage1_bioregion import EMB, scorer, shared, knn_mean, combine, dor, unit_rows, auc  # noqa: E402

oc, d25 = s1.oc, s1.d25
WHITEN_MAX_ROWS = 60_000          # condition.whiten.fit_whitener default


# --------------------------------------------------------------------------- whitener (split as fit_whitener)
def cov_stats(X, seed=shared.SEED, max_rows=WHITEN_MAX_ROWS):
    """The shrink-independent part of condition.whiten.fit_whitener: mean and covariance of the unit rows."""
    X = np.asarray(X, dtype=np.float32)
    if len(X) < X.shape[1] + 2:
        raise ValueError(f"need more rows than dimensions; got {len(X)} rows for {X.shape[1]} bands")
    if len(X) > max_rows:
        X = X[np.random.default_rng(seed).choice(len(X), max_rows, replace=False)]
    Z = unit_rows(X).astype(np.float64)
    mu = Z.mean(axis=0)
    return mu, np.cov(Z - mu, rowvar=False)


def whitener(stats, shrink):
    """The rest of fit_whitener; returns (mu float32, W float32) exactly as Whitener stores them."""
    mu, C = stats
    if not 0.0 <= shrink <= 1.0:
        raise ValueError(f"shrink must be in [0, 1], got {shrink}")
    if shrink > 0:
        C = (1.0 - shrink) * C + shrink * (np.trace(C) / C.shape[0]) * np.eye(C.shape[0])
    w, V = np.linalg.eigh(C)
    w = np.maximum(w, 1e-6 * w.max())
    W = V @ np.diag(w ** -0.5) @ V.T
    return np.asarray(mu, np.float32), np.asarray(W, np.float32)


def wrows(Xu, w):
    """Whitened unit rows of already-unit rows Xu (the second step of Whitener.__call__)."""
    return unit_rows((Xu - w[0]) @ w[1])


# --------------------------------------------------------------------------- setting-independent context
class Year:
    def __init__(self, y):
        N = scorer.national(y)
        self.adj = N.attrs["adj"]
        N.attrs = {}
        self.role = N["role"].to_numpy()
        self.bid = N["bioregion_id"].to_numpy().astype(int)
        self.xy = N[["x", "y"]].to_numpy()
        self.X = N[EMB].to_numpy(np.float32)
        self.Xu = unit_rows(self.X)
        self.crop_flag = N["cultivated_test"].to_numpy().astype(bool)
        self.iav = N["iav"].to_numpy(float)
        self.d_old = N["d_old_m"].to_numpy(float)
        self.core = N["niaps_frac3"].to_numpy() > 1 - 1e-6
        self.inv_any = N["niaps_frac3"].to_numpy() > 0          # any mapped invasion (no_inv_ref rule)
        self.core_km = N["core_km"].to_numpy()
        self.good_idx = np.flatnonzero(self.role == "good")           # oth_all of the reference, in order

    def others(self, b):
        """Rows (into the national arrays) of oth = natural points outside bioregion b, in reference order."""
        g = self.good_idx
        return g[self.bid[g] != b]

    def adj_select(self, b, oth, depth_km, rng):
        """stage1_bioregion.adj_select on oth given as national row indices; returns positions within oth."""
        idx = np.flatnonzero(np.isin(self.bid[oth], list(self.adj.get(int(b), set()))) & (self.core_km[oth] >= depth_km))
        if len(idx) > s1.ADJ_CAP:
            idx = np.sort(rng.choice(idx, s1.ADJ_CAP, replace=False))
        return idx


class Region:
    """Setting-independent pieces of stage1_bioregion.region for one bioregion (2022 sample)."""

    def __init__(self, Y, b):
        self.b = b
        self.rows = np.flatnonzero(Y.bid == b)
        r = self.rows
        role = Y.role[r]
        self.crop = Y.crop_flag[r] & (role == "bad")
        self.good, self.aband = role == "good", role == "unlabelled"
        self.built = (role == "bad") & ~self.crop
        self.bad = role == "bad"
        self.ok = not (self.good.sum() < oc.MIN_LAB or self.crop.sum() < oc.MIN_LAB or self.aband.sum() < oc.MIN_ABAND)
        if not self.ok:
            return
        self.xy, self.Xu, self.iav, self.d_old = Y.xy[r], Y.Xu[r], Y.iav[r], Y.d_old[r]
        self.core = Y.core[r]
        self.inv_any = Y.inv_any[r]
        self.oth = Y.others(b)
        self.xyo = Y.xy[self.oth]
        lab = np.flatnonzero(self.good | self.crop)
        fr_fold, self.fr_k, _, tw = d25.folds_and_weights(str(b), self.xy[lab], self.xy[self.aband])
        fold = np.full(len(r), -1)
        fold[lab] = fr_fold
        wt = np.full(len(r), np.nan)
        wt[lab] = tw
        bi = np.flatnonzero(self.built)
        if len(bi):
            nn = cKDTree(self.xy[lab]).query(self.xy[bi])[1]
            fold[bi] = fr_fold[nn]
            wt[bi] = tw[nn]
        self.fold, self.wt = fold, wt
        gi = np.flatnonzero(self.good & ~self.core)
        self.nat_probe = np.zeros(len(r), bool)
        self.nat_probe[gi if len(gi) <= oc.PROBE_CAP else
                       np.random.default_rng([shared.SEED, b, 1]).choice(gi, oc.PROBE_CAP, replace=False)] = True
        self.use_inv = int(self.core.sum()) >= s1.MIN_NIAPS
        self.stats, self.ia_probe = [], []
        for f in range(self.fr_k):
            self.stats.append(cov_stats(Y.X[r][(self.good | self.aband) & (fold != f)]))
            cand = Y.adj_select(b, self.oth, s1.ADJ_PROBE_KM, np.random.default_rng([shared.SEED, b, f, 3]))
            self.ia_probe.append(cand[np.random.default_rng([shared.SEED, b, f, 4]).random(len(cand)) < s1.ADJ_PROBE])
        self.full_stats = cov_stats(Y.X[r][self.good | self.aband])   # stage2_local.build / model20 fit set


class Ctx:
    def __init__(self):
        t0 = time.time()
        self.Y = {y: Year(y) for y in (2022, 2025)}
        self.ns = ne.nested_split()
        self.sp = s1.split()
        Y = self.Y[2022]
        self.R = {b: Region(Y, b) for b in s1.REGIONS}
        self.full20 = {y: cov_stats(self.Y[y].X[self._r20(y)]) for y in (2022, 2025)}
        pl = pd.read_parquet(paths.POINTS / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
        pl = pl[pl["set"] == "plot"].reset_index(drop=True)
        pl["efg"] = pl["efg"].fillna("NA")
        fmap = dict(zip(self.sp["plot_pids"], self.sp["plot_fold"]))
        pl["hold"] = pl["pid"].map(fmap).isin(self.sp["hold_plot_folds"])
        pw = pd.read_parquet(paths.TUNING / "plot_twcv_weights.parquet")   # twcv_weights.py
        assert pw["fold"].tolist() == [fmap[p] for p in pw["pid"]], "plot TWCV weights use other folds"
        wmap = dict(zip(pw["pid"], pw["w"]))
        self.plots = {}
        for y in (2022, 2025):
            q = pl.merge(pd.read_parquet(paths.POINTS / f"emb_{y}.parquet"), on="pid", how="inner")
            self.plots[y] = {"Xu": unit_rows(q[EMB].to_numpy(np.float32)), "xy": q[["x", "y"]].to_numpy(),
                             "cls": q["cls"].to_numpy(), "efg": q["efg"].to_numpy(), "hold": q["hold"].to_numpy(),
                             "pf": q["pid"].map(fmap).to_numpy(), "w": q["pid"].map(wmap).to_numpy(float)}
        for Yy in self.Y.values():                     # raw embeddings only feed the covariances above
            Yy.X = None
        self.seconds = round(time.time() - t0, 1)

    def _r20(self, y):
        Y = self.Y[y]
        r = np.flatnonzero(Y.bid == 20)
        role = Y.role[r]
        return r[(role == "good") | (role == "unlabelled")]


# --------------------------------------------------------------------------- knn_mean with a reusable pool
class Pool:
    """A reference pool with its KD-tree and transposed rows built once; knn() is stage1_bioregion.knn_mean line
    for line (same chunks, same float32 products, same kernel), so it returns the same bits."""

    def __init__(self, Zr, xyr):
        self.n = len(Zr)
        self.ZrT = np.ascontiguousarray(np.asarray(Zr, np.float32).T)
        self.tr = cKDTree(xyr) if self.n else None

    def knn(self, Zq, xyq, k, excl):
        out = np.full(len(Zq), np.nan, np.float32)
        if self.n < k or not len(Zq):
            return out
        Zq = np.ascontiguousarray(Zq, np.float32)
        for s in range(0, len(Zq), s1.CHUNK):
            q = slice(s, s + s1.CHUNK)
            S = Zq[q] @ self.ZrT
            n_ex = np.zeros(S.shape[0], np.int64)
            if excl > 0:
                ex = cKDTree(xyq[q]).sparse_distance_matrix(self.tr, excl, output_type="ndarray")
                if len(ex):
                    S[ex["i"], ex["j"]] = -2.0
                    n_ex = np.bincount(ex["i"], minlength=S.shape[0])
            r = s1._kernels.topk_mean_rows(S, k)
            r[(S.shape[1] - n_ex) < k] = np.nan
            out[q] = r
        return out


def knn_many(pools, Zq, xyq, k, excls):
    """{(pool name, excl): Pool.knn(Zq, xyq, k, excl)} for several pools and exclusion radii, with the same chunks
    as knn_mean; per chunk the query KD-tree is built once and each pool's product once (copied per radius), so
    every value is the bits Pool.knn would give."""
    out = {(n, e): np.full(len(Zq), np.nan, np.float32) for n in pools for e in excls}
    live = {n: p for n, p in pools.items() if p.n >= k}
    if not len(Zq) or not live:
        return out
    Zq = np.ascontiguousarray(Zq, np.float32)
    for s in range(0, len(Zq), s1.CHUNK):
        q = slice(s, s + s1.CHUNK)
        tq = cKDTree(xyq[q]) if max(excls) > 0 else None
        for n, p in live.items():
            S0 = Zq[q] @ p.ZrT
            for j, e in enumerate(excls):
                S = S0 if j == len(excls) - 1 else S0.copy()
                n_ex = np.zeros(S.shape[0], np.int64)
                if e > 0:
                    ex = tq.sparse_distance_matrix(p.tr, e, output_type="ndarray")
                    if len(ex):
                        S[ex["i"], ex["j"]] = -2.0
                        n_ex = np.bincount(ex["i"], minlength=S.shape[0])
                r = s1._kernels.topk_mean_rows(S, k)
                r[(S.shape[1] - n_ex) < k] = np.nan
                out[(n, e)][q] = r
    return out


DIST_MAX = 500          # natural probes per bioregion fold used for the neighbour distances (seeded subsample)


def geo_knn_km(p, Zq, xyq, k, excl):
    """Geographic distance (km) from each query to the k references the score uses (the k most similar after the
    exclusion radius); (n_q, k) array, NaN rows where fewer than k references remain. Ties may order differently
    from the top-k kernel; the distances are a summary only."""
    out = np.full((len(Zq), k), np.nan)
    if p is None or p.n < k or not len(Zq):
        return out
    Zq = np.ascontiguousarray(Zq, np.float32)
    xr = p.tr.data
    for s in range(0, len(Zq), s1.CHUNK):
        q = slice(s, s + s1.CHUNK)
        S = Zq[q] @ p.ZrT
        n_ex = np.zeros(S.shape[0], np.int64)
        if excl > 0:
            ex = cKDTree(xyq[q]).sparse_distance_matrix(p.tr, excl, output_type="ndarray")
            if len(ex):
                S[ex["i"], ex["j"]] = -2.0
                n_ex = np.bincount(ex["i"], minlength=S.shape[0])
        idx = np.argpartition(-S, k - 1, axis=1)[:, :k]
        d = np.linalg.norm(xyq[q][:, None, :] - xr[idx], axis=-1) / 1000.0
        d[(S.shape[1] - n_ex) < k] = np.nan
        out[q] = d
    return out


# --------------------------------------------------------------------------- stage1_bioregion.region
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
    for f in range(R.fr_k):
        w = whitener(R.stats[f], float(P["shrink"]))
        Z = wrows(R.Xu, w)                  # all rows of the bioregion, as the reference (same BLAS blocking)
        ia_probe = R.ia_probe[f]
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([shared.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(R.good & (fold != f))
        st = G[(iav[G] <= np.nanquantile(iav[R.crop & (fold != f)], P["cut"])) & far[G]]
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
                acc[name].append(score(Z[q], xy[q]))
                if name in ("nat", "crop", "built", "inv"):
                    acc[f"{name}_w"].append(R.wt[q])
        if len(ia_probe) and use_adj:
            acc["adj"].append(score(Zo(ia_probe), R.xyo[ia_probe]))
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
    return {"bioregion": int(R.b), "auc_crop": a_crop, "auc_built": a_built, "auc_tr": a_tr,
            "auc_built_unw": auc(c["nat"], c["built"]) if enough_b else np.nan,
            "auc_inv": auc(c["nat"], c["inv"]), "auc_adj": auc(c["nat"], c["adj"]),
            "auc_inv_w": auc(c["nat"], c["inv"], c["nat_w"], c["inv_w"]),
            "auc_crop_unw": auc(c["nat"], c["crop"]),
            "nat_scored": float(np.isfinite(c["nat"]).mean()) if len(c["nat"]) else 0.0,
            "n_stable_min": int(min(n_st)) if n_st else 0, "n_built": int(np.isfinite(c["built"]).sum()),
            "d_good_km": dm["G"], "d_bad_km": dm["bad"], "d_conv_km": dm["B"], "d_adj_km": dm["A"],
            "d_inv_km": dm["I"]}


# --------------------------------------------------------------------------- full-data bioregion model
def build(C, y, b, P, stats, strict):
    """Pools of the full-data model of bioregion b. strict = stage2_local.build's size checks (thr_shift);
    not strict = stage1_bioregion.model20 (no checks)."""
    Y = C.Y[y]
    k = int(P["k"])
    r = np.flatnonzero(Y.bid == b)
    role = Y.role[r]
    crop = Y.crop_flag[r] & (role == "bad")
    good, aband, bad = role == "good", role == "unlabelled", role == "bad"
    if strict and (good.sum() < 40 or crop.sum() < 40 or (good | aband).sum() < 500):
        return None
    w = whitener(stats, float(P["shrink"]))
    iav, xy = Y.iav[r], Y.xy[r]
    st = good & (iav <= np.nanquantile(iav[crop], P["cut"])) & s1.far_rule(Y.d_old[r], P["old_km"])
    if P.get("no_inv_ref"):
        st &= ~Y.inv_any[r]
    if strict and st.sum() < max(25, k):
        return None
    core = Y.core[r]
    Z = wrows(Y.Xu[r], w)
    oth = Y.others(b)
    ia = Y.adj_select(b, oth, P["adj_km"], np.random.default_rng([shared.SEED, b]))
    pools = {"good": (Z[st], xy[st]), "conv": (Z[bad], xy[bad])}
    if len(ia) >= k:
        pools["adj"] = (wrows(Y.Xu[oth[ia]], w), Y.xy[oth[ia]])
    if core.sum() >= (25 if strict else s1.MIN_NIAPS):
        pools["niaps"] = (Z[core], xy[core])
    return {"Xu": Y.Xu[r], "w": w, "xy": xy, "pools": pools, "stable": st, "bad": bad, "n_st": int(st.sum())}


def thr_shift(C, b, P):
    m = build(C, 2022, b, P, C.R[b].full_stats, strict=True)
    if m is None:
        return None
    rs = np.random.default_rng([shared.SEED, b, 7])
    si, ci = np.flatnonzero(m["stable"]), np.flatnonzero(m["bad"])
    si = si if len(si) <= ne.N_THR else np.sort(rs.choice(si, ne.N_THR, replace=False))
    ci = ci if len(ci) <= ne.N_THR else np.sort(rs.choice(ci, ne.N_THR, replace=False))
    q = np.r_[si, ci]
    Zq, xy = wrows(m["Xu"][q], m["w"]), m["xy"][q]      # whitened as a subset, as stage2_local
    y = np.r_[np.ones(len(si), bool), np.zeros(len(ci), bool)]
    k = int(P["k"])
    pools = {t: Pool(*v) for t, v in m["pools"].items()}       # trees and transposes shared by both radii
    radii = (3000.0, ne.FAR_KM * 1000.0)
    r = knn_many(pools, Zq, xy, k, radii)                   # one product per pool and chunk for both radii
    thr = []
    for excl in radii:
        mG = r[("good", excl)]
        T = [dor(mG, r[(t, excl)]) for t in ("conv", "adj", "niaps") if t in pools]
        thr.append(s2.youden(combine(T, P["agg_t"]), y))
    return thr[0] - thr[1]


def plots_J(C, P, pairs):
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    out = {}
    for y in (2022, 2025):
        m = build(C, y, 20, P, C.full20[y], strict=False)
        q = C.plots[y]
        Zq, xq = wrows(q["Xu"], m["w"]), q["xy"]
        mG = knn_mean(Zq, xq, *m["pools"]["good"], k, excl)
        T = [dor(mG, knn_mean(Zq, xq, *m["pools"][t], k, excl)) for t in ("conv", "adj", "niaps") if t in m["pools"]]
        s = combine(T, P["agg_t"])
        parts = [("search", ~q["hold"]), ("hold", q["hold"])]
        for i, pr in enumerate(pairs):
            parts += [(f"outer_{i}", np.isin(q["pf"], pr)), (f"inner_{i}", ~np.isin(q["pf"], pr))]
        for part, msk in parts:
            cls, efg, ss = q["cls"][msk], q["efg"][msk], s[msk]
            v = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
            out[f"J_{part}_{y}"] = float(np.nanmean(v))
            ww = q["w"][msk]
            v = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)], ww[(efg == t) & (cls == a)],
                     ww[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
            out[f"Jw_{part}_{y}"] = float(np.nanmean(v))
        out[f"plots_scored_{y}"] = float(np.isfinite(s).mean())
        out[f"n_stable20_{y}"] = m["n_st"]
    return out


def evaluate(P, C=None, regions=None):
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
    """Persistent worker: one JSON setting per stdin line -> one RESULT line on stdout."""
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
        except Exception:                               # report, keep serving
            res = {"params": p, "error": traceback.format_exc()[-2000:]}
        print("RESULT " + json.dumps(res, default=float), flush=True)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--serve"]:
        serve()
    else:
        arg = sys.argv[1] if len(sys.argv) > 1 else "{}"
        print("RESULT " + json.dumps(evaluate(json.loads(arg)), default=float))
