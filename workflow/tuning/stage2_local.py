"""Stage 2 of the tuning: scores one candidate setting of the local (1 km cell) DoR as a local-bioregion hybrid.

The bioregion-scope parameters are fixed (the stage-1 pick, `--base <json>`, default deployed); stage 2 varies
  k_local  references per pool a local ring must hold, and the k of the local k-NN mean (5-100)
  excl_km  per-probe reference exclusion, both scopes (0-10 km)
  pad      ring inner radius: >= 0.5 -> exclusion + half the 1 km cell diagonal (deployed); < 0.5 -> exclusion only,
           measured from the cell centre (pixels then left with < k_local refs fall back to the bioregion score)
The ring grows (8 km ... 1,000 km) until it holds k_local stable and k_local converted references; a pixel has a
LOCAL score when its ring is found and holds fewer stable references than the whole bioregion pool (a ring that
has swallowed the bioregion is the bioregion score).

Objectives (maximised; on the fixed PPS sample of 4,000 old-field cells from stage2_inputs.py, 2022):
  local_share   area share of old-field pixels with a local score
  neg_radius    minus the median ring radius (km) of the local pixels
  decisive      1 - indeterminate share of the hybrid class (local where available, else bioregion), interval
                from N_BOOT reference bootstraps per cell as workflow/scoring/score_oldfields.py (all pools
                resampled), thresholds = Youden per bioregion and scope on a fixed national subsample of stable
                references vs converted
  J_hyb         J on the search-fold training plots with the hybrid score (2022)
  neg_contam    minus the absolute contamination: |mean over national old-field sample points of
                hybrid DoR(excl) - hybrid DoR(max(excl, 5 km))|, the shift caused by near references. The
                absolute value is used because with no exclusion the shift is negative (near converted references
                pull DoR down), and a signed version would reward that bias.
Constraint: transformed AUC (stage-1 evaluator, bioregion scope, this exclusion) not more than 0.01 below
the stage-2 start point (trial 0). Expert classification points are never read.
Inputs: results/tuning/stage2_cells_2022.parquet (stage2_inputs.py), the national sample and plot tables.
Outputs: one "RESULT {...}" JSON line on stdout.
Run: pixi run python workflow/tuning/stage2_local.py '{"k_local": 15}' [--base base.json]
Imported by evaluator_base.py (build, youden).
"""
from __future__ import annotations

import paths
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from numba import njit, prange
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import stage1_bioregion as s1  # noqa: E402
from stage1_bioregion import EMB, scorer, shared, unit_rows, fit_whitener, knn_mean, combine, dor  # noqa: E402

DEPLOYED2 = {"k_local": 25, "excl_km": 3.0, "pad": 1.0}
STEPS = (8, 10, 12, 16, 20, 25, 30, 40, 50, 60, 75, 100, 125, 150, 200, 250, 300, 400, 500, 750, 1000)
CELL, N_BOOT, L_TOP, FAR_KM = 1000.0, 100, 400, 5.0
N_THR, N_OLD = 600, 300


# --------------------------------------------------------------------------- models (stage-1 parameters)
def build(N, b, P):
    df = N[N["bioregion_id"] == b].reset_index(drop=True)
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband, bad = role == "good", role == "unlabelled", role == "bad"
    if good.sum() < 40 or crop.sum() < 40 or (good | aband).sum() < 500:
        return None
    w = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), shrink=float(P["shrink"]), seed=shared.SEED)
    W = lambda X: unit_rows((unit_rows(np.asarray(X, np.float32)) - w.mu) @ w.W)  # noqa: E731
    Z, xy = W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy()
    iav = df["iav"].to_numpy(float)
    st = good & (iav <= np.nanquantile(iav[crop], P["cut"])) & s1.far_rule(df["d_old_m"], P["old_km"])
    if st.sum() < max(25, int(P["k"])):
        return None
    oth = N[(N["role"] == "good") & (N["bioregion_id"] != b)].reset_index(drop=True)
    ia = s1.adj_select(b, oth, N.attrs["adj"], P["adj_km"], np.random.default_rng([shared.SEED, b]))
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    pools = {"good": (Z[st], xy[st]), "conv": (Z[bad], xy[bad])}
    if len(ia) >= int(P["k"]):
        pools["adj"] = (W(oth[EMB].to_numpy(np.float32)[ia]), oth[["x", "y"]].to_numpy()[ia])
    if core.sum() >= 25:
        pools["niaps"] = (Z[core], xy[core])
    trees = {p: cKDTree(v[1]) for p, v in pools.items()}
    return {"W": W, "pools": pools, "trees": trees, "df": df, "stable": st}


# --------------------------------------------------------------------------- bootstrap pieces (as score_oldfields)
def sorted_dists(Zq, xyq, Zr, xyr, excl, L=L_TOP):
    D = 1.0 - Zq @ Zr.T
    if excl > 0:
        ex = cKDTree(xyq).sparse_distance_matrix(cKDTree(xyr), excl, output_type="ndarray")
        if len(ex):
            D[ex["i"], ex["j"]] = np.inf
    L = min(L, D.shape[1])
    I = np.argpartition(D, L - 1, axis=1)[:, :L] if L < D.shape[1] else np.tile(np.arange(D.shape[1]), (len(D), 1))
    Ds = np.take_along_axis(D, I, 1)
    o = np.argsort(Ds, axis=1, kind="stable")
    return (np.ascontiguousarray(np.take_along_axis(Ds, o, 1), np.float64),
            np.ascontiguousarray(np.take_along_axis(I, o, 1)))


@njit(parallel=True, cache=True)
def boot_topk(D, I, mult, k):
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


def mult_of(n, rng):
    idx = rng.integers(0, n, size=(N_BOOT, n))
    out = np.zeros((N_BOOT, n), np.int16)
    np.add.at(out, (np.repeat(np.arange(N_BOOT), n), idx.ravel()), 1)
    return out


def youden(s, y):
    ok = np.isfinite(s)
    s, y = s[ok], y[ok]
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    o = np.argsort(-s)
    tpr, fpr = np.cumsum(y[o]) / y.sum(), np.cumsum(~y[o]) / (~y).sum()
    so = s[o]
    end = np.r_[so[1:] != so[:-1], True]
    return float(so[int(np.argmax(np.where(end, tpr - fpr, -np.inf)))])


# --------------------------------------------------------------------------- scoring with rings
def cells_of(xy):
    cx, cy = np.floor(xy[:, 0] / CELL).astype(np.int64), np.floor(xy[:, 1] / CELL).astype(np.int64)
    key = cx * 10_000_000 + cy
    uk, inv = np.unique(key, return_inverse=True)
    first = np.zeros(len(uk), np.int64)
    first[inv[::-1]] = np.arange(len(inv))[::-1]
    cen = np.c_[(cx[first] + 0.5) * CELL, (cy[first] + 0.5) * CELL]
    return uk, inv, cen


def rings(m, cen, k_loc, inner):
    """Ring radius (km) per cell centre, NaN if none; `local` False where the ring holds the whole stable pool."""
    tg, tc = m["trees"]["good"], m["trees"]["conv"]
    n_good = len(m["pools"]["good"][0])
    r = np.full(len(cen), np.nan)
    todo = np.ones(len(cen), bool)
    cnt = lambda t, c, R: t.query_ball_point(c, R, return_length=True) - t.query_ball_point(c, inner, return_length=True)  # noqa: E731
    for R in STEPS:
        i = np.flatnonzero(todo)
        if not len(i):
            break
        ok = (cnt(tg, cen[i], R * 1e3) >= k_loc) & (cnt(tc, cen[i], R * 1e3) >= k_loc)
        r[i[ok]] = R
        todo[i[ok]] = False
    full = np.zeros(len(cen), bool)
    f = np.isfinite(r)
    if f.any():
        full[f] = np.array([len(tg.query_ball_point(c, R * 1e3)) for c, R in zip(cen[f], r[f])]) >= n_good
    return r, f & ~full


def score_points(m, X, xy, P, excl, k_loc, pad, boot=None, thr=None, rng_seed=0):
    """Bioregion and local DoR of probes (same bioregion); with `boot` (bioregion multiplicities) also the
    hybrid class per probe against `thr` = (thr_bio, thr_loc)."""
    k = int(P["k"])
    Zq = np.ascontiguousarray(m["W"](X), np.float32)
    pools = m["pools"]
    mG = knn_mean(Zq, xy, *pools["good"], k, excl)
    mB = {t: knn_mean(Zq, xy, *pools[t], k, excl) for t in ("conv", "adj", "niaps") if t in pools}
    fixed = [t for t in mB if t != "conv"]
    d_bio = combine([dor(mG, v) for v in mB.values()], P["agg_t"])
    uk, inv, cen = cells_of(xy)
    inner = excl + (CELL * np.sqrt(2) / 2 if pad >= 0.5 else 0.0)
    r_km, local = rings(m, cen, k_loc, inner)
    d_loc = np.full(len(X), np.nan)
    cls = np.full(len(X), -1, np.int8) if boot is not None else None
    width = np.full(len(X), np.nan) if boot is not None else None
    mB_loc_fixed = {t: knn_mean(Zq, xy, *pools[t], k_loc, excl) for t in fixed}
    for c in range(len(uk)):
        rows = np.flatnonzero(inv == c)
        loc_ok = local[c]
        if loc_ok:
            R = r_km[c] * 1e3
            ig = np.array(m["trees"]["good"].query_ball_point(cen[c], R), np.int64)
            ic = np.array(m["trees"]["conv"].query_ball_point(cen[c], R), np.int64)
            pg = (pools["good"][0][ig], pools["good"][1][ig])
            pc = (pools["conv"][0][ic], pools["conv"][1][ic])
            g = knn_mean(Zq[rows], xy[rows], *pg, k_loc, excl)
            T = [dor(g, knn_mean(Zq[rows], xy[rows], *pc, k_loc, excl))] + [dor(g, mB_loc_fixed[t][rows]) for t in fixed]
            d_loc[rows] = combine(T, P["agg_t"])
        if boot is None:
            continue
        rng = np.random.default_rng([shared.SEED, rng_seed, int(uk[c] % 2**31)])
        Zr, xr = Zq[rows], xy[rows]

        def bm(pool, mult, kk):
            D, I = sorted_dists(Zr, xr, pool[0], pool[1], excl)
            return boot_topk(D, I, mult, kk)
        bb = {p: bm(pools[p], boot[p], k) for p in ("good", "conv", *fixed)}
        hyb_loc = loc_ok and np.isfinite(d_loc[rows]).all()
        if hyb_loc:
            bG = bm(pg, mult_of(len(pg[0]), rng), k_loc)
            bC = bm(pc, mult_of(len(pc[0]), rng), k_loc)
            bF = {t: bm(pools[t], boot[t], k_loc) for t in fixed}
            point = d_loc[rows]
            th = thr[1]
        else:
            bG, bC, bF, point, th = bb["good"], bb["conv"], {t: bb[t] for t in fixed}, d_bio[rows], thr[0]
        Bd = combine([dor(bG, bC)] + [dor(bG, bF[t]) for t in fixed], P["agg_t"])
        dlt = (Bd - point[None, :]).ravel()
        dlt = dlt[np.isfinite(dlt)]
        if not len(dlt) or not np.isfinite(th) or not np.isfinite(point).all():
            continue
        lo_s, hi_s = np.quantile(dlt, [0.025, 0.975])
        lo, hi = point + lo_s, point + hi_s
        cls[rows] = np.where(lo > th, 2, np.where(hi < th, 0, 1))
        width[rows] = hi - lo
    return {"bio": d_bio, "loc": d_loc, "r_km": r_km[inv], "local": local[inv], "cls": cls, "width": width}


# --------------------------------------------------------------------------- evaluation
def evaluate(P2, base):
    t0 = time.time()
    P = {**s1.DEPLOYED, **base}
    P2 = {**DEPLOYED2, **P2}
    k_loc, excl, pad = int(P2["k_local"]), P2["excl_km"] * 1000.0, float(P2["pad"])
    P["excl_km"] = P2["excl_km"]
    N = scorer.national(2022)
    S = pd.read_parquet(paths.TUNING / "stage2_cells_2022.parquet")
    rng0 = np.random.default_rng([shared.SEED, 2])
    cells_out, contam, thr_used = [], [], {}
    for b in sorted(S.bioregion_id.astype(int).unique()):
        m = build(N, b, P)
        if m is None:
            continue
        df = m["df"]
        role = df["role"].to_numpy()
        # thresholds: fixed subsample of stable references and converted points, each scored with its own exclusion
        rs = np.random.default_rng([shared.SEED, b, 7])
        si, ci = np.flatnonzero(m["stable"]), np.flatnonzero(role == "bad")
        si = si if len(si) <= N_THR else np.sort(rs.choice(si, N_THR, replace=False))
        ci = ci if len(ci) <= N_THR else np.sort(rs.choice(ci, N_THR, replace=False))
        q = np.r_[si, ci]
        sc = score_points(m, df[EMB].to_numpy(np.float32)[q], df[["x", "y"]].to_numpy()[q], P, excl, k_loc, pad)
        y = np.r_[np.ones(len(si), bool), np.zeros(len(ci), bool)]
        thr = (youden(sc["bio"], y), youden(sc["loc"], y))
        thr_used[b] = thr
        # pixels
        Sb = S[S.bioregion_id == b]
        boot = {p: mult_of(len(v[0]), np.random.default_rng([shared.SEED, 2022, b, i]))
                for i, (p, v) in enumerate(m["pools"].items())}
        r = score_points(m, Sb[EMB].to_numpy(np.float32), Sb[["x", "y"]].to_numpy(), P, excl, k_loc, pad,
                         boot=boot, thr=thr, rng_seed=b)
        hyb = np.where(r["local"] & np.isfinite(r["loc"]), r["loc"], r["bio"])
        cells_out.append(pd.DataFrame({"bioregion_id": b, "cell": Sb.cell.to_numpy(),
                                       "local": r["local"] & np.isfinite(r["loc"]), "r_km": r["r_km"],
                                       "cls": r["cls"], "width": r["width"], "hyb": hyb}))
        # contamination: national old-field sample points, hybrid DoR at excl vs at max(excl, 5 km)
        oi = np.flatnonzero(role == "unlabelled")
        if len(oi):
            oi = oi if len(oi) <= N_OLD else np.sort(rng0.choice(oi, N_OLD, replace=False))
            X, xy = df[EMB].to_numpy(np.float32)[oi], df[["x", "y"]].to_numpy()[oi]
            a = score_points(m, X, xy, P, excl, k_loc, pad)
            far = max(excl, FAR_KM * 1000.0)
            f = score_points(m, X, xy, P, far, k_loc, pad)
            ha = np.where(a["local"] & np.isfinite(a["loc"]), a["loc"], a["bio"])
            hf = np.where(f["local"] & np.isfinite(f["loc"]), f["loc"], f["bio"])
            contam.append(ha - hf)
    C = pd.concat(cells_out, ignore_index=True)
    per_cell = C.groupby("cell").agg(local=("local", "first"), r_km=("r_km", "first"),
                                     dec=("cls", lambda c: float(np.mean(np.isin(c[c >= 0], (0, 2)))) if (c >= 0).any() else np.nan),
                                     width=("width", "median"))
    loc = per_cell[per_cell.local]
    dc = np.concatenate(contam) if contam else np.array([np.nan])
    obj = {"local_share": float(per_cell.local.mean()),
           "neg_radius": -float(loc.r_km.median()) if len(loc) else -1000.0,
           "decisive": float(per_cell.dec.mean()),
           "neg_contam": -abs(float(np.nanmean(dc)))}    # bias in either direction is bad
    # constraints: stage-1 evaluator at this exclusion (bioregion scope) + hybrid J on the training plots
    r1 = s1.evaluate({**P})
    obj["J_hyb"] = hybrid_J(N, P, excl, k_loc, pad)
    cons = {"auc_tr": r1["objectives"]["auc_tr"], "J_bio": r1["objectives"]["J"]}
    info = {"share_ring_le50km": float((per_cell.local & (per_cell.r_km <= 50)).mean()),
            "contam_median": float(np.nanmedian(dc)), "median_width": float(per_cell.width.median()), "contam_mean": float(np.nanmean(dc)),
            "contam_p90": float(np.nanpercentile(dc, 90)), "n_cells": int(len(per_cell)),
            "cells_unclassified": float(per_cell.dec.isna().mean())}
    return {"params": {**P2}, "base": P, "objectives": obj, "holdout": {}, "constraints": cons, "info": info,
            "seconds": round(time.time() - t0, 1)}


def hybrid_J(N, P, excl, k_loc, pad):
    """Hybrid (local else bioregion) J on the search-fold training plots, 2022."""
    sp = s1.split()
    pl = pd.read_parquet(paths.POINTS / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
    pl = pl[pl["set"] == "plot"].reset_index(drop=True)
    pl["efg"] = pl["efg"].fillna("NA")
    fmap = dict(zip(sp["plot_pids"], sp["plot_fold"]))
    pl = pl[~pl["pid"].map(fmap).isin(sp["hold_plot_folds"])]
    q = pl.merge(pd.read_parquet(paths.POINTS / "emb_2022.parquet"), on="pid", how="inner")
    m = build(N, 20, P)
    r = score_points(m, q[EMB].to_numpy(np.float32), q[["x", "y"]].to_numpy(), P, excl, k_loc, pad)
    s = np.where(r["local"] & np.isfinite(r["loc"]), r["loc"], r["bio"])
    cls, efg = q["cls"].to_numpy(), q["efg"].to_numpy()
    v = [s1.auc(s[(efg == t) & (cls == a)], s[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
    return float(np.nanmean(v))


if __name__ == "__main__":
    args = sys.argv[1:]
    base = {}
    if "--base" in args:
        i = args.index("--base")
        base = json.loads(Path(args[i + 1]).read_text())
        args = args[:i] + args[i + 2:]
    a = args[0] if args else "--deployed"
    P2 = {} if a == "--deployed" else json.loads(a)
    print("RESULT " + json.dumps(evaluate(P2, base), default=float))
