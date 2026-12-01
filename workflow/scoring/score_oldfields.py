"""Local-ring AND bioregion v8 for every abandoned pixel, each with a 95% interval and a condition class.

SINCE 2026-11-22 (user): scorer.CONFIG "v3_k25" (k 25, shrink .625, cut .05, old 2 km, power mean p -10,
adjacent >= 28.5 km, pools >= 35). 2026-11-12 .. 11-22: "nested_inv": bioregion k = scorer.K = 35, shrink 0.525, mean
of the terms, cut 0.05, old-field buffer 3 km, adjacent >= 8.25 km, invaded points never references (scorer.ref_rule);
2026-11-10 .. 11-12 "nested_final": k 17, cut 0.05, old-field 4 km, adjacent >= 1.25 km). Local k = scorer.K_LOCAL = 25, used for every
local term incl. the adjacent / NIAPS terms of the local score and their bootstrap draws). The local ring now
grows until it reaches the bioregion's extent (STEPS up to 2,000 km; the pools are the bioregion's, so a ring
wider than the bioregion is its whole pool): every pixel of a bioregion with a model has a local score. Where
a bioregion's local threshold cannot be fitted, the hybrid class falls back to the bioregion class (57_).

Paper design (user, 2026-10-18):
  * Two scores per pixel, both reported.
    - bioregion: the deployed v8 (scorer.score_final): stable-natural good pool and converted (cropland +
      built-up) pool of the whole bioregion, plus adjacent-bioregion naturals and core NIAPS as further bad
      ends; k = 25; 3 km exclusion.
    - local: the same three-term v8, but the stable-natural and converted pools are only the references in
      a ring around the pixel's 1 km cell: outer radius 8 km, widened 10, 12, 16, 20, 25, 30, 40, 50 km
      until the ring holds >= 25 of each (v8's k) beyond 3 km + the cell half-diagonal, so every pixel of
      the cell keeps >= 25 after its own 3 km exclusion. Bioregion pools only (the ring is clipped to the
      bioregion by construction). Adjacent-bioregion and NIAPS pools stay national, as in deployed v8.
      No ring within 50 km -> local score is NaN (scope "none"); the bioregion score is still there.
  * Interval: bootstrap of the reference pools (every pool resampled with replacement, N_BOOT draws: good,
    converted, adjacent-bioregion and NIAPS; user, 2026-10-19 -- before that the adjacent / NIAPS pools were
    held fixed, which under min left pixels whose lowest term is adjacent or NIAPS with too narrow an
    interval). The reference-sampling error is shared by all pixels that share a pool,
    so it is estimated once per 1 km cell on up to N_REP of its pixels and applied to every pixel of the
    cell as a shift: [dor + q2.5(boot - point), dor + q97.5(boot - point)] (as the SA pipeline does per
    stand; pipeline/src/condition/score.py). Local good / converted draws are per cell; bioregion draws (and the adjacent / NIAPS draws,
    whose pools are the same at both scales) once per bioregion.
  * Reference pool (2026-10-24; 2026-11-12 also not invaded): stable naturals beyond the old-field buffer (scorer.ref_rule);
    `stable` in the national output means the same (threshold positives, knots, persistence benchmark).
  * Threshold: per bioregion and scope, Youden's J between stable naturals and converted points of the
    national sample, scored with the same scope (each point's own 3 km excluded).
  * Class: good if the interval is above the threshold, poor if below, indistinguishable if it straddles.
  * 0..1 map value: ClassicHCAS spline, the deployed knot definition (scorer.fit_final_calibration) refitted
    on the national sample's scores of the same scope and aggregation (bio and local knots).
  * Aggregation of the per-term DoRs (2026-10-19): scorer.AGG (min; DOR_AGG overrides) gives the primary
    columns. mean / min / harm are all scored in the same pass, intervals included (the k-NN and bootstrap
    work is shared; only the last combine differs), and the per-term mean distances are stored, so the point
    score of any other aggregation is post-processing (its interval is not: that needs the bootstrap draws).
  * The no-NIAPS robustness variant (converted + adjacent terms only) comes from the same pass: the models
    and pools are identical, only the NIAPS term is left out of the combine.

Outputs (per year; <v> = "" and "noniaps_"):
  results/oldfield_scores[_noniaps]/<v><year>_<shard>.parquet  pid, bioregion_id, cell_x, cell_y, r_km,
       dor_loc, lo_loc, hi_loc, cls_loc, v8_loc, dor_bio, lo_bio, hi_bio, cls_bio, v8_bio, reported (primary
       aggregation), dor_/lo_/hi_/cls_{loc,bio}_<agg> for the other aggregations; the main file also has the
       per-term mean distances m_good_bio, m_conv_bio, m_adj, m_niaps, m_good_loc, m_conv_loc
  results/<v>oldfield_scores_national_<year>.parquet sample points, same score columns (threshold fitting)
  results/<v>oldfield_scores_thresholds_<year>.json  {bioregion: {loc, bio, loc_<agg>, bio_<agg>}}
  results/<v>oldfield_scores_calibration_<year>.json local knots (x_values) and bio knots (x_values_bio)
Run: pixi run python workflow/scoring/score_oldfields.py 2022 2025      (DOR_TEST=<bioregion> scores only one shard group;
     DOR_ALL_NATURALS=1 uses every natural as the good pool -> results/oldfield_scores_allnat/, allnat_* files, no
     no-NIAPS variant). Shards already written are skipped (resume).
"""
import glob
import json
import os
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from numba import njit, prange
from scipy.spatial import cKDTree

import paths
import scorer
import spline
import shared
from shared import EMB

sys.path.insert(0, str(paths.PACKAGE / "rust_kernels" / "python"))
import condition_rs as rs    # noqa: E402

AEF = paths.EXTRACTED / "aef" / "abandoned"
if os.environ.get("DOR_NO_NIAPS"):
    sys.exit("DOR_NO_NIAPS is gone: the no-NIAPS variant is written by the main run (noniaps_* files)")
ALL_NAT = os.environ.get("DOR_ALL_NATURALS") == "1"  # robustness: good pool = all naturals (no stability cut)
if ALL_NAT:
    scorer.CUT = 1.0          # iav <= max cropland iav: in effect every natural point (also used by stable_mask)
# Decision-defence sensitivity runs (user, 2026-11-07): DOR_CUT=<q> moves the stability cut (cropland quantile,
# deployed 0.02); DOR_NOADJ=1 drops the adjacent-bioregion contrast pool. Each writes its own tagged files and
# no no-NIAPS variant.
CUT_ENV = os.environ.get("DOR_CUT")
if CUT_ENV:
    scorer.CUT = float(CUT_ENV)
NOADJ = os.environ.get("DOR_NOADJ") == "1"
# DOR_NEAR=1 (user, 2026-11-07): the local ring starts just beyond the 3 km exclusion (outer radius 4 km) and
# widens until it holds >= 25 stable references and >= 25 converted points; the bioregion score is the special
# case for cells that never reach that (ring clipped to the bioregion pools, so a very wide ring = bioregion).
NEAR = os.environ.get("DOR_NEAR") == "1"
INVREF = os.environ.get("DOR_INV_REF") == "1"   # 2026-11-12: invaded points allowed as references (scorer.NO_INV_REF off)
EXTRA = ((f"cut{round(float(CUT_ENV) * 1000):03d}_" if CUT_ENV else "") + ("noadj_" if NOADJ else "")
         + ("near_" if NEAR else "") + ("invref_" if INVREF else "") + ("gridfull_" if scorer.GRID_FULL else ""))
AGG = scorer.AGG
AGGS = tuple(dict.fromkeys((AGG, "mean", "min", "harm")))       # primary first
VARIANTS = {"": scorer.TERMS} if ALL_NAT else {"": scorer.TERMS, "noniaps_": ("conv", "adj")}
if EXTRA:
    VARIANTS = {"": ("conv", "niaps") if NOADJ else scorer.TERMS}
M_COLS = ("m_good_bio", "m_conv_bio", "m_adj", "m_niaps", "m_good_loc", "m_conv_loc")
STEPS = ((4, 5, 6, 7, 8, 10, 12, 14, 16, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500) if NEAR
         else (8, 10, 12, 16, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000))   # to bioregion extent
KB, KL = scorer.K, scorer.K_LOCAL          # bioregion and local k
MIN_LOCAL, CELL, N_BOOT, N_REP, L_TOP = KL, 1000.0, 200, 16, 400
INNER = scorer.EXCL + CELL * np.sqrt(2) / 2
CLS = np.array(["poor", "indistinguishable", "good", "no_data"])
TEST = os.environ.get("DOR_TEST")
# Rust kernels for the per-cell interval work (pipeline/rust_kernels/src/v8.rs; bit-identical to the numpy /
# numba path, tests/test_v8.py). DOR_RUST=0 uses the numpy / numba path.
RUST = os.environ.get("DOR_RUST", "1") == "1" and rs.AVAILABLE


def pfx(v):
    """File prefix of variant `v` (same order as before: test_, noniaps_, allnat_)."""
    return (("test_" if TEST else "") + ("noold_" if scorer.NO_OLDRULE else "") + EXTRA + v
            + ("allnat_" if ALL_NAT else ""))


def out_dir(v):
    d = paths.RESULTS / ("oldfield_scores" + ("_noniaps" if v else "") + ("_allnat" if ALL_NAT else "")
                                + ("_noold" if scorer.NO_OLDRULE else "") + ("_" + EXTRA.rstrip("_") if EXTRA else ""))
    d.mkdir(parents=True, exist_ok=True)
    return d


def done(f):
    """Shard already written by this code with the same primary aggregation (the column names encode it)."""
    if not f.exists():
        return False
    names = set(pq.read_schema(f).names)
    return all(col("dor", sc, a) in names for a in AGGS for sc in ("loc", "bio"))


def col(name, sc, a):
    """Column name: the primary aggregation keeps the old names (dor_bio), the others get a suffix."""
    return f"{name}_{sc}" if a == AGG else f"{name}_{sc}_{a}"


# ---------------------------------------------------------------- k-NN pieces
def pool_of(Z, xy):
    return (np.ascontiguousarray(Z, np.float32), xy, cKDTree(xy))


def sorted_dists(Zq, tq, Zr, tr, L=L_TOP):
    """Per probe: the L smallest cosine distances to the pool (refs within 3 km set to inf), and their
    pool indices, ascending. tq, tr: cKDTrees of the probe and pool coordinates."""
    D = 1.0 - Zq @ Zr.T
    ex = tq.sparse_distance_matrix(tr, scorer.EXCL, output_type="ndarray")
    if len(ex):
        D[ex["i"], ex["j"]] = np.inf
    L = min(L, D.shape[1])
    I = np.argpartition(D, L - 1, axis=1)[:, :L] if L < D.shape[1] else np.tile(np.arange(D.shape[1]), (len(D), 1))
    Ds = np.take_along_axis(D, I, 1)
    o = np.argsort(Ds, axis=1, kind="stable")
    return np.ascontiguousarray(np.take_along_axis(Ds, o, 1), np.float64), np.ascontiguousarray(np.take_along_axis(I, o, 1))


@njit(parallel=True, cache=True)    # parallel over draws: 3.5x faster than serial here (tested 2026-10-19)
def boot_topk(D, I, mult, k):
    """(n_boot, n_rep): mean of the k smallest distances when pool row j appears mult[b, j] times.
    NaN where the stored prefix (or the finite distances) cannot supply k."""
    B, n = mult.shape[0], D.shape[0]
    out = np.full((B, n), np.nan)
    for b in prange(B):
        for r in range(n):
            s, c = 0.0, 0
            for j in range(D.shape[1]):
                d = D[r, j]
                if not np.isfinite(d):
                    break
                w = mult[b, I[r, j]]
                if w == 0:
                    continue
                t = min(w, k - c)
                s += t * d
                c += t
                if c == k:
                    break
            if c == k:
                out[b, r] = s / k
    return out


def multiplicities(n, rng, B=N_BOOT):
    """(B, n) int16 counts of each pool row in B resamples of size n with replacement."""
    return _counts(rng.integers(0, n, size=(B, n)))


@njit(cache=True)
def _counts(idx):
    B, n = idx.shape
    out = np.zeros((B, n), np.int16)
    for b in range(B):
        for j in range(n):
            out[b, idx[b, j]] += 1
    return out


def combos(R):
    """{(variant, agg): combined DoR} for every variant and aggregation, from the per-term DoRs R."""
    return {(v, a): scorer.combine(R, a, terms) for v, terms in VARIANTS.items() for a in AGGS}


def boot_means(Zr_q, xy_q, tq, pool, mult, k=None):
    """(n_boot, n_rep) bootstrap k-NN means (k default KB) of the rep probes against `pool` (mult: resample counts)."""
    k = KB if k is None else k
    Zr, xyr, tr = pool
    if RUST:
        return rs.v8_boot_prefix(Zr_q @ Zr.T, xy_q, xyr, scorer.EXCL, L_TOP, mult, k)
    D, I = sorted_dists(Zr_q, tq, Zr, tr)
    return boot_topk(D, I, mult, k)


def boot_means_rng(Zr_q, xy_q, tq, pool, rng, k=None):
    """boot_means (k default KL: local pools) with mult = multiplicities(len(pool), rng); the Rust kernel draws
    the counts itself."""
    k = KL if k is None else k
    if RUST:
        return rs.v8_boot_prefix_rng(Zr_q @ pool[0].T, xy_q, pool[1], scorer.EXCL, L_TOP, rng, N_BOOT, k)
    return boot_means(Zr_q, xy_q, tq, pool, multiplicities(len(pool[0]), rng), k)


def knn_local(Zq, xyq, pool):
    """scorer.knn_mean (same BLAS products); the exclusion + top-k in Rust needs no k-d trees."""
    if not RUST:
        return scorer.knn_mean(Zq, xyq, pool, k=KL)
    Zr, xyr, _ = pool
    ZrT = np.ascontiguousarray(Zr.T)
    out = np.empty(len(Zq), np.float32)
    for s in range(0, len(Zq), scorer.CHUNK):
        q = slice(s, s + scorer.CHUNK)
        out[q] = rs.v8_excl_topk(Zq[q] @ ZrT, xyq[q], xyr, scorer.EXCL, KL)
    return out


def cell_shifts(bG, bB, point):
    """(n_combos, 2) interval shifts from bootstrap m_good bG and m_bad per term bB, point = {combo: dor at rep}."""
    if RUST:
        # the Rust kernel knows mean / min / harm; power means ("pmean<p>", since 2026-11-22) take the numpy path
        T = [t for t in scorer.TERMS if t in bB]
        keys = list(point)
        rk = [k for k in keys if k[1] in rs._AGG_CODE]
        pk = [k for k in keys if k[1] not in rs._AGG_CODE]
        out = np.empty((len(keys), 2))
        if rk:
            out[[keys.index(k) for k in rk]] = rs.v8_cell_shifts(
                bG, np.stack([bB[t] for t in T]), np.stack([point[k] for k in rk]),
                [[t in VARIANTS[v] for t in T] for v, _ in rk], [a for _, a in rk], shared.EPS)
        if pk:
            R = scorer.ratios(bG, bB)
            boot = {(v, a): scorer.combine(R, a, VARIANTS[v]) for v, a in pk}
            out[[keys.index(k) for k in pk]] = shifts(boot, {k: point[k] for k in pk})
        return out
    return shifts(combos(scorer.ratios(bG, bB)), point)


def shifts(boot, point):
    """(n_combos, 2) 2.5 / 97.5 % quantiles of boot[c] - point[c] (each (B, n_rep) and (n_rep,)), NaNs ignored.
    One vectorised np.quantile when every draw is finite (the common case), else nanquantile per combo;
    both give the same numbers as nanquantile on each combo."""
    D = np.stack([(boot[c] - point[c][None, :]).ravel() for c in boot])
    fin = np.isfinite(D)
    if fin.all():
        return np.quantile(D, [0.025, 0.975], axis=1).T
    out = np.full((len(D), 2), np.nan)
    for i, d in enumerate(D):
        if fin[i].any():
            out[i] = np.nanquantile(d, [0.025, 0.975])
    return out


# ---------------------------------------------------------------- one bioregion's pixels
def ring_radius(m, cen):
    tg, tc = m.pools["good"][2], m.pools["conv"][2]
    r = np.full(len(cen), np.nan)
    todo = np.ones(len(cen), bool)
    ring = lambda t, c, R: (t.query_ball_point(c, R, return_length=True)
                            - t.query_ball_point(c, INNER, return_length=True))
    for R in STEPS:
        i = np.flatnonzero(todo)
        if not len(i):
            break
        ok = (ring(tg, cen[i], R * 1e3) >= MIN_LOCAL) & (ring(tc, cen[i], R * 1e3) >= MIN_LOCAL)
        r[i[ok]] = R
        todo[i[ok]] = False
    return r


def score_group(m, X, xy, boot_bio, seed):
    """All pixels of one bioregion in one shard. Returns {"base": columns shared by every variant,
    (variant, agg, scope): (dor, lo, hi)}."""
    n = len(X)
    Zq = np.ascontiguousarray(m.whiten(X), np.float32)
    # bioregion score: the deployed v8, term by term (same calls as scorer.score)
    mG_bio = scorer.knn_mean(Zq, xy, m.pools["good"])
    mB = {t: scorer.knn_mean(Zq, xy, m.pools[t]) for t in scorer.TERMS if t in m.pools}
    fixed = {t: v for t, v in mB.items() if t != "conv"}
    # adjacent / NIAPS terms of the LOCAL score: same national pools, local k
    fixed_loc = fixed if KL == KB else {t: scorer.knn_mean(Zq, xy, m.pools[t], k=KL) for t in fixed}
    dor_bio = {c: d.astype(np.float32) for c, d in combos(scorer.ratios(mG_bio, mB)).items()}
    keys = list(dor_bio)

    cx, cy = np.floor(xy[:, 0] / CELL).astype(np.int64), np.floor(xy[:, 1] / CELL).astype(np.int64)
    key = cx * 10_000_000 + cy
    uk, inv = np.unique(key, return_inverse=True)
    first = np.zeros(len(uk), np.int64)
    first[inv[::-1]] = np.arange(n)[::-1]
    cen = np.c_[(cx[first] + 0.5) * CELL, (cy[first] + 0.5) * CELL]
    r_km = ring_radius(m, cen)

    dor_loc = {c: np.full(n, np.nan, np.float32) for c in keys}
    sh_loc = np.full((len(keys), n, 2), np.nan, np.float32)
    sh_bio = np.full((len(keys), n, 2), np.nan, np.float32)
    mG_loc, mC_loc = np.full(n, np.nan, np.float32), np.full(n, np.nan, np.float32)
    order = np.argsort(inv, kind="stable")
    bounds = np.r_[0, np.cumsum(np.bincount(inv, minlength=len(uk)))]
    Zg, xyg, _ = m.pools["good"]
    Zc, xyc, _ = m.pools["conv"]
    boot_use = boot_bio
    for c in range(len(uk)):
        rows = order[bounds[c]:bounds[c + 1]]
        rng = np.random.default_rng([shared.SEED, seed, int(uk[c] % 2**31)])
        rep = rows if len(rows) <= N_REP else rng.choice(rows, N_REP, replace=False)
        Zr_q, xy_q = Zq[rep], xy[rep]
        tq = None if RUST else cKDTree(xy_q)
        # bioregion interval: bioregion pools, draws shared by the whole bioregion; the adjacent / NIAPS
        # pools are the same at both scales, so their draws serve the local interval too
        bb = {p: boot_means(Zr_q, xy_q, tq, m.pools[p], boot_use[p]) for p in ("good", "conv", *fixed)}
        bG, bC, fx = bb["good"], bb["conv"], {t: bb[t] for t in fixed}
        sh_bio[:, rows] = cell_shifts(bG, {"conv": bC, **fx}, {k: dor_bio[k][rep] for k in keys})[:, None, :]
        if np.isnan(r_km[c]):
            continue
        # local pools: references within r_km of the cell centre (per-pixel 3 km exclusion below)
        R = r_km[c] * 1e3
        ig = np.array(m.pools["good"][2].query_ball_point(cen[c], R), np.int64)
        ic = np.array(m.pools["conv"][2].query_ball_point(cen[c], R), np.int64)
        if RUST:     # no k-d trees needed
            pg, pc = ((np.ascontiguousarray(Z[i], np.float32), p[i], None) for Z, p, i in ((Zg, xyg, ig), (Zc, xyc, ic)))
        else:
            pg, pc = pool_of(Zg[ig], xyg[ig]), pool_of(Zc[ic], xyc[ic])
        mG = knn_local(Zq[rows], xy[rows], pg)
        mC = knn_local(Zq[rows], xy[rows], pc)
        mG_loc[rows], mC_loc[rows] = mG, mC
        for k, d in combos(scorer.ratios(mG, {"conv": mC, **{t: v[rows] for t, v in fixed_loc.items()}})).items():
            dor_loc[k][rows] = d
        bG = boot_means_rng(Zr_q, xy_q, tq, pg, rng)
        bC = boot_means_rng(Zr_q, xy_q, tq, pc, rng)
        fx_loc = fx if KL == KB else {t: boot_means(Zr_q, xy_q, tq, m.pools[t], boot_use[t], KL) for t in fixed}
        sh_loc[:, rows] = cell_shifts(bG, {"conv": bC, **fx_loc}, {k: dor_loc[k][rep] for k in keys})[:, None, :]
    nan = np.full(n, np.nan, np.float32)
    out = {"base": {"cell_x": cx, "cell_y": cy, "r_km": r_km[inv].astype(np.float32),
                    "m_good_bio": mG_bio, "m_conv_bio": mB["conv"], "m_adj": mB.get("adj", nan),
                    "m_niaps": mB.get("niaps", nan), "m_good_loc": mG_loc, "m_conv_loc": mC_loc}}
    for i, (v, a) in enumerate(keys):
        for sc, d, sh in (("loc", dor_loc[(v, a)], sh_loc[i]), ("bio", dor_bio[(v, a)], sh_bio[i])):
            out[(v, a, sc)] = (d, d + sh[:, 0], d + sh[:, 1])
    return out


def classify(lo, hi, thr):
    c = np.full(len(lo), 3, np.int8)
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(thr)
    c[ok] = 1
    c[ok & (lo > thr)] = 2
    c[ok & (hi < thr)] = 0
    return c


# ---------------------------------------------------------------- national sample: thresholds + knots
def youden(s, y):
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    o = np.argsort(-s)
    tpr = np.cumsum(y[o]) / y.sum()
    fpr = np.cumsum(~y[o]) / (~y).sum()
    so = s[o]
    end = np.r_[so[1:] != so[:-1], True]      # cut only after a complete group of tied scores
    j = int(np.argmax(np.where(end, tpr - fpr, -np.inf)))
    return float(so[j])


def stable_mask(C):
    st = np.zeros(len(C), bool)
    for _, d in C.groupby("bioregion_id"):
        crop = (d.role == "bad") & d.cultivated_test.astype(bool)
        if crop.sum() == 0:
            continue
        cut = np.nanquantile(d.loc[crop, "iav"], scorer.CUT)
        st[C.index.get_indexer(d.index[(d.role == "good") & (d.iav <= cut) & scorer.ref_rule(d)])] = True
    return st


def run(year):
    t0 = time.time()
    N = scorer.national(year)
    oth_u = scorer.unit_rows(N[EMB].to_numpy(np.float32))
    models = {}
    for b in sorted(int(v) for v in N["bioregion_id"].dropna().unique()):
        if TEST and b != int(TEST):
            continue
        m = scorer.build(N, b, year, oth_u=oth_u)
        if not isinstance(m, str):
            models[b] = m
    boot = {b: {p: multiplicities(len(m.pools[p][0]), np.random.default_rng([shared.SEED, year, b, i]))
                for i, p in enumerate(("good", "conv", "adj", "niaps")) if p in m.pools} for b, m in models.items()}
    print(f"{year}: {len(models)} models ({time.time() - t0:.0f}s)", flush=True)

    def score_df(df, X, tag):
        """{"base": shared columns, (variant, agg, scope): (dor, lo, hi)} for every row of df (NaN if unscored)."""
        b_all = df["bioregion_id"].to_numpy()
        xy = df[["x", "y"]].to_numpy(float)
        ok = np.isfinite(X).all(1)
        nan = lambda: np.full(len(df), np.nan, np.float32)    # noqa: E731
        res = {"base": {k: nan() for k in ("r_km",) + M_COLS}}
        res["base"]["cell_x"] = np.floor(xy[:, 0] / CELL).astype(np.int64)
        res["base"]["cell_y"] = np.floor(xy[:, 1] / CELL).astype(np.int64)
        for v in VARIANTS:
            for a in AGGS:
                for sc in ("loc", "bio"):
                    res[(v, a, sc)] = (nan(), nan(), nan())
        for b in np.unique(b_all[np.isfinite(b_all)]):
            if int(b) not in models:
                continue
            i = np.flatnonzero((b_all == b) & ok)
            if len(i):
                r = score_group(models[int(b)], X[i], xy[i], boot[int(b)], seed=zlib.crc32(f"{tag}|{int(b)}".encode()))
                for k, val in r["base"].items():
                    res["base"][k][i] = val
                for k, trip in r.items():
                    if k != "base":
                        for dst, val in zip(res[k], trip):
                            dst[i] = val
        return res

    def columns(res, v, with_m):
        """Flat output columns of variant v: base (+ per-term distances), dor/lo/hi per scope and aggregation."""
        o = {k: val for k, val in res["base"].items() if with_m or k not in M_COLS}
        for a in AGGS:
            for sc in ("loc", "bio"):
                for name, val in zip(("dor", "lo", "hi"), res[(v, a, sc)]):
                    o[col(name, sc, a)] = val
        return o

    def knots_of(R, c):
        """Deployed knot definition (scorer.fit_final_calibration) on score column c of the national sample R."""
        R = R[R[c].notna()]
        return [float(R[c].quantile(0.001)), float(R.loc[R.role == "bad", c].median()),
                float(R.loc[R.stable, c].median()), float(R[c].quantile(0.999))]

    # national sample -> per-bioregion thresholds and calibration knots, per variant
    t = time.time()
    res = score_df(N, N[EMB].to_numpy(np.float32), "nat")
    thr, knots = {}, {}
    for v in VARIANTS:
        C = N[["pid", "role", "bioregion_id", "cultivated_test", "iav", "d_old_m"]].copy()
        C = C.assign(**columns(res, v, with_m=not v))
        C["stable"] = stable_mask(C)
        C["reported"] = ~C.bioregion_id.isin(list(scorer.SKIP))
        C.attrs = {}
        C.to_parquet(paths.RESULTS / f"{pfx(v)}oldfield_scores_national_{year}.parquet", index=False)
        thr[v] = {}
        for b, d in C.groupby("bioregion_id"):
            keep = d.stable | (d.role == "bad")
            y = d.stable[keep].to_numpy()
            thr[v][int(b)] = {col("", sc, a)[1:]: youden(d.loc[keep, col("dor", sc, a)].to_numpy(float), y)
                              for a in AGGS for sc in ("loc", "bio")}
        R = C[C.reported]
        knots[v] = {sc: knots_of(R, f"dor_{sc}") for sc in ("loc", "bio")}
        knots_all = {col("", sc, a)[1:]: knots_of(R, col("dor", sc, a)) for a in AGGS for sc in ("loc", "bio")}
        for sc, k in knots[v].items():
            if not (np.all(np.isfinite(k)) and np.all(np.diff(k) > 0)):
                raise ValueError(f"{v or 'main'} {sc} knots not finite and strictly increasing: {k}")
        (paths.RESULTS / f"{pfx(v)}oldfield_scores_thresholds_{year}.json").write_text(json.dumps(thr[v], indent=1))
        (paths.RESULTS / f"{pfx(v)}oldfield_scores_calibration_{year}.json").write_text(json.dumps(
            {"year": year, "x_values": knots[v]["loc"], "x_values_bio": knots[v]["bio"],
             "y_values": list(spline.Y_DEFAULT), "n_points": int(R.dor_loc.notna().sum()),
             "n_points_bio": int(R.dor_bio.notna().sum()), "aggregation": AGG, "knots_all": knots_all, "terms": list(VARIANTS[v]),
             "score": f"local-ring (x_values) and bioregion (x_values_bio) DoR, {AGG} of the terms"}, indent=1))
        if not v and AGG == "mean" and not ALL_NAT:   # the bio knots must reproduce the deployed ones
            dep = json.loads((paths.RESULTS / f"point_scores_calibration_{year}.json").read_text())["x_values"]
            print(f"  bio knots vs deployed (mean): max |diff| {np.max(np.abs(np.subtract(knots[v]['bio'], dep))):.2e}",
                  flush=True)
        print(f"national sample{' (' + v.rstrip('_') + ')' if v else ''}: {len(C):,} points, local score for "
              f"{C.dor_loc.notna().mean():.1%}", flush=True)
    print(f"national sample scored ({time.time() - t:.0f}s)", flush=True)

    pts = pd.read_parquet(AEF / "points.parquet", columns=["pid", "x", "y", "bioregion_id"]).set_index("pid")
    shards = [s for s in sorted(glob.glob(str(AEF / f"{year}_*.parquet"))) if "tmp" not in s]
    t, n_px = time.time(), 0
    for s in shards:
        name = Path(s).name
        if not TEST and all(done(out_dir(v) / (pfx(v) + name)) for v in VARIANTS):
            continue
        e = pd.read_parquet(s)
        df = pts.loc[e["pid"].to_numpy()].reset_index()
        if TEST:
            keep = (df.bioregion_id == int(TEST)).to_numpy()
            if not keep.any():
                continue
            df, e = df[keep].reset_index(drop=True), e[keep].reset_index(drop=True)
        res = score_df(df, e[EMB].to_numpy(np.float32), name)
        for v in VARIANTS:
            o = pd.DataFrame({"pid": df.pid, "bioregion_id": df.bioregion_id, **columns(res, v, with_m=not v)})
            tb = df.bioregion_id.map(lambda b: thr[v].get(int(b), {}) if pd.notna(b) else {})
            for a in AGGS:
                for sc in ("loc", "bio"):
                    th = tb.map(lambda d: d.get(col("", sc, a)[1:], np.nan)).to_numpy(float)
                    o[col("cls", sc, a)] = pd.Categorical.from_codes(
                        classify(o[col("lo", sc, a)].to_numpy(), o[col("hi", sc, a)].to_numpy(), th), categories=list(CLS))
            for sc in ("bio", "loc"):
                o[f"cindex_{sc}"] = spline.calibrate(o[f"dor_{sc}"].to_numpy(float), knots[v][sc],
                                                     spline.Y_DEFAULT).astype(np.float32)
            o["reported"] = ~o.bioregion_id.isin(list(scorer.SKIP))
            tmp = out_dir(v) / (pfx(v) + Path(s).stem + ".tmp.parquet")
            o.to_parquet(tmp, index=False)
            tmp.replace(out_dir(v) / (pfx(v) + name))
        n_px += len(df)
        print(f"  {name}: {len(df):,} px, local {np.isfinite(res[('', AGG, 'loc')][0]).mean():.0%} "
              f"({time.time() - t:.0f}s total)", flush=True)
        if TEST:
            break
    dt = time.time() - t
    print(f"{year}: {n_px:,} pixels in {dt:.0f}s ({dt / max(n_px, 1) * 1e6:.1f} us/pixel)", flush=True)


for y in sys.argv[1:]:
    run(int(y))
