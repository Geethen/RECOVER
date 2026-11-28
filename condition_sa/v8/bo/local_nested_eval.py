"""Nested tuning of the LOCAL-scope DoR (user, 2026-11-10): evaluator. Spec fixed before any result was read.

Grid (exhaustive, no Bayesian optimisation): k_local in KL_GRID x ring cap r_max in RMAX_GRID (km; None = the
ring may grow to the bioregion's extent, as 41_v8_local.py). m_ring = 1 (a ring must hold >= k_local stable AND
>= k_local converted references beyond 3 km + half the 1 km cell diagonal from the cell centre, as 41_).
Local score (as 41_, one change): near-natural and converted pools = the references within the ring radius of
the probe's 1 km cell centre, k_local-NN mean, the probe's own 3 km excluded; the adjacent-bioregion and NIAPS
terms use their bioregion-scope k-NN means (k = the bioregion k, NOT k_local: user decision 10 Nov, so only the
ring pools vary with the local settings); terms combined with the bioregion agg_t, each term's good mean = the
local one. Hybrid = local score where a ring is found within r_max, else the bioregion score.
Comparators in the same pass: "bio" (bioregion score only) and "legacy" (the 41_ rule deployed 10 Nov:
k_local 25, ring grows to the bioregion, adjacent / NIAPS terms at k_local 25).

Out-of-fold design = nested_eval_fast.region (k-NNDM folds and TWCV weights per bioregion, whitener, stable
cut and pools from the other folds; rings are built from those fold-restricted pools only). The bioregion-scope
part reproduces nested_eval_fast.region exactly ("bio" auc_tr / auc_inv_w are checked against it).
Per bioregion and configuration: TWCV-weighted transformed AUC (mean of cropland and built-up AUCs), TWCV-weighted
invaded AUC, natural probes scored, share of probes scored locally, paired cropland AUC on the probes scored
locally (hybrid and bioregion score on the same probes), median CV ring radius of natural / cropland probes.
Plots (J): the full-data bioregion-20 model of each year as nested_eval_fast.plots_J; rings from its pools.
Old-field locality (full-data pools, fixed PPS sample of 4,000 old-field cells, stage2_cells_2022.parquet):
per cell, ring radius per k_local and, per configuration, the mean over the cell's pixels of
0.5 x (median km to the near-natural references used + median km to the converted references used); the local
ring's references where the cell is local, else the bioregion pools' (k = bioregion k).
Run: pixi run --as-is python v8/bo/local_nested_eval.py <name> '<bioregion params json>' [--regions 20,63]
     -> runs/local_nested/table_<name>.json + cells_<name>.parquet
"""
from __future__ import annotations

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
import nested_eval_fast as nf  # noqa: E402
from nested_eval_fast import Pool, knn_many, whitener, wrows  # noqa: E402
from stage1_eval import EMB, lib, combine, dor, auc, unit_rows  # noqa: E402
import stage1_eval as s1  # noqa: E402

OUT = HERE / "runs" / "local_nested"
KL_GRID = (10, 13, 17, 20, 25, 35, 50)
RMAX_GRID = (25, 50, 75, 100, 150, 200, 300, None)
LEGACY_K = 25
STEPS = (8, 10, 12, 16, 20, 25, 30, 40, 50, 75, 100, 150, 200, 300, 500, 750, 1000, 2000)   # 41_v8_local.STEPS
CELL = 1000.0
EXCL = 3000.0
INNER = EXCL + CELL * np.sqrt(2) / 2
CHUNK = 1024
FAR = 1e12                                # "radius" that admits the whole pool


def cfg_name(kl, rm):
    return f"k{kl}_r{'all' if rm is None else rm}"


CONFIGS = ["bio", "legacy"] + [cfg_name(kl, rm) for kl in KL_GRID for rm in RMAX_GRID]


# --------------------------------------------------------------------------- kernels
@njit(parallel=True, cache=True)
def ring_topk(S, cen, xyr, R, ks, xyq, geo):
    """Per query i and k index j (ks ascending): mean cosine distance (1 - similarity) over the ks[j] most similar
    references that lie within R[i, j] m of cen[i] and are not excluded (S < -1.5 marks a reference within the
    probe's exclusion radius); NaN where R is NaN or fewer than ks[j] remain. Summation as
    _kernels.topk_mean_rows (k-slot descending buffer, float32 1 - g summed in float64). With geo, also the
    median km from xyq[i] to those references. R is non-decreasing in k, so k is processed from the largest
    down and the buffer of the largest k at a radius serves the smaller k at the same radius (its prefix)."""
    nq, nr = S.shape
    nk = ks.shape[0]
    out = np.full((nq, nk), np.nan, np.float32)
    gd = np.full((nq, nk), np.nan)
    kmax = ks[nk - 1]
    for i in prange(nq):
        buf = np.empty(kmax, np.float32)
        bi = np.empty(kmax, np.int64)
        lastR = -1.0
        n = 0
        kb = 0
        for jj in range(nk):
            j = nk - 1 - jj
            Rj = R[i, j]
            if not np.isfinite(Rj):
                continue
            k = ks[j]
            if Rj != lastR:
                kb = k
                for t in range(kb):
                    buf[t] = -np.inf
                    bi[t] = -1
                R2 = Rj * Rj
                n = 0
                for r in range(nr):
                    v = S[i, r]
                    if v < -1.5:
                        continue
                    dx = xyr[r, 0] - cen[i, 0]
                    dy = xyr[r, 1] - cen[i, 1]
                    if dx * dx + dy * dy > R2:
                        continue
                    n += 1
                    if v > buf[kb - 1]:
                        p = kb - 1
                        while p > 0 and buf[p - 1] < v:
                            buf[p] = buf[p - 1]
                            bi[p] = bi[p - 1]
                            p -= 1
                        buf[p] = v
                        bi[p] = r
                lastR = Rj
            if n < k:
                continue
            acc = 0.0
            for t in range(k):
                acc += np.float32(1.0) - buf[t]
            out[i, j] = np.float32(acc / k)
            if geo:
                d = np.empty(k)
                for t in range(k):
                    ex = xyr[bi[t], 0] - xyq[i, 0]
                    ey = xyr[bi[t], 1] - xyq[i, 1]
                    d[t] = np.sqrt(ex * ex + ey * ey) / 1000.0
                gd[i, j] = np.median(d)
    return out, gd


def sims(Zq, xyq, pool, lo, hi):
    """Similarity block of queries lo:hi against a Pool, references within EXCL of the probe marked -2."""
    S = Zq[lo:hi] @ pool.ZrT
    ex = cKDTree(xyq[lo:hi]).sparse_distance_matrix(pool.tr, EXCL, output_type="ndarray")
    if len(ex):
        S[ex["i"], ex["j"]] = -2.0
    return S


def ring_means(Zq, xyq, cen, pool, R, ks, geo=False):
    """ring_topk over chunks of queries; R (nq, nk) in metres."""
    nq = len(Zq)
    out = np.full((nq, len(ks)), np.nan, np.float32)
    gd = np.full((nq, len(ks)), np.nan)
    if pool is None or pool.n == 0 or nq == 0:
        return out, gd
    Zq = np.ascontiguousarray(Zq, np.float32)
    xr = np.ascontiguousarray(pool.tr.data, np.float64)
    for s in range(0, nq, CHUNK):
        e = min(nq, s + CHUNK)
        o, g = ring_topk(sims(Zq, xyq, pool, s, e), cen[s:e], xr, np.ascontiguousarray(R[s:e]),
                         np.asarray(ks, np.int64), xyq[s:e], geo)
        out[s:e], gd[s:e] = o, g
    return out, gd


def cell_centre(xy):
    return np.c_[(np.floor(xy[:, 0] / CELL) + 0.5) * CELL, (np.floor(xy[:, 1] / CELL) + 0.5) * CELL]


def ring_radius(cen, tg, tc, ks):
    """(n, len(ks)) ring radius in km (first STEP with >= k of both pools in (INNER, R]); NaN if none."""
    n = len(cen)
    cg_in = tg.query_ball_point(cen, INNER, return_length=True)
    cc_in = tc.query_ball_point(cen, INNER, return_length=True)
    cg = np.stack([tg.query_ball_point(cen, R * 1e3, return_length=True) - cg_in for R in STEPS], 1)
    cc = np.stack([tc.query_ball_point(cen, R * 1e3, return_length=True) - cc_in for R in STEPS], 1)
    out = np.full((n, len(ks)), np.nan)
    st = np.asarray(STEPS, float)
    for j, k in enumerate(ks):
        ok = (cg >= k) & (cc >= k)
        first = np.argmax(ok, 1)
        has = ok.any(1)
        out[has, j] = st[first[has]]
    return out


def hybrid(bio, loc, r_km, rm):
    """Hybrid score and local flag for one configuration: loc where a ring within rm km exists."""
    use = np.isfinite(r_km) & np.isfinite(loc) & ((r_km <= rm) if rm is not None else True)
    return np.where(use, loc, bio), use


# --------------------------------------------------------------------------- one bioregion, all configurations
def region_local(C, R, P):
    Y = C.Y[2022]
    k = int(P["k"])
    far = s1.far_rule(R.d_old, P["old_km"])
    fold, xy, iav = R.fold, R.xy, R.iav
    ks = np.asarray(KL_GRID, np.int64)
    ks_leg = np.asarray([LEGACY_K], np.int64)
    groups = ("nat", "crop", "built", "inv")
    acc = {c: {g: [] for g in groups} for c in CONFIGS}
    usel = {c: {g: [] for g in groups} for c in CONFIGS}
    wts = {g: [] for g in groups}
    bio_all = {g: [] for g in groups}
    rad = {g: [] for g in ("nat", "crop")}
    n_st = []
    for f in range(R.fr_k):
        w = whitener(R.stats[f], float(P["shrink"]))
        Z = wrows(R.Xu, w)
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([lib.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, R.ia_probe[f])
        G = np.flatnonzero(R.good & (fold != f))
        st = G[(iav[G] <= np.nanquantile(iav[R.crop & (fold != f)], P["cut"])) & far[G]]
        n_st.append(len(st))
        if len(st) < max(s1.MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        cn = np.flatnonzero(R.core & (fold != f))
        use_adj = len(ia_pool) >= k
        pG, pB = Pool(Z[st], xy[st]), Pool(Z[Bi], xy[Bi])
        pA = Pool(wrows(Y.Xu[R.oth[ia_pool]], w), R.xyo[ia_pool]) if use_adj else None
        pI = Pool(Z[cn], xy[cn]) if R.use_inv and len(cn) >= k else None
        pools = {n: p for n, p in (("G", pG), ("B", pB), ("A", pA), ("I", pI)) if p is not None}
        fixed = [n for n in ("A", "I") if n in pools]
        masks = {"nat": R.nat_probe, "crop": R.crop, "built": R.built, "inv": R.core if R.use_inv else None}
        for g, m in masks.items():
            if m is None:
                continue
            q = np.flatnonzero(m & (fold == f))
            if not len(q):
                continue
            Zq, xq = Z[q], xy[q]
            rb = knn_many(pools, Zq, xq, k, (EXCL,))
            mG = rb[("G", EXCL)]
            bio = combine([dor(mG, rb[(n, EXCL)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])
            r25 = knn_many({n: pools[n] for n in fixed}, Zq, xq, LEGACY_K, (EXCL,)) if fixed else {}
            cen = cell_centre(xq)
            r_km = ring_radius(cen, pG.tr, pB.tr, ks)
            r_leg = ring_radius(cen, pG.tr, pB.tr, ks_leg)
            Rm = np.where(np.isfinite(r_km), r_km * 1e3, np.nan)
            gl, _ = ring_means(Zq, xq, cen, pG, Rm, ks)
            cl, _ = ring_means(Zq, xq, cen, pB, Rm, ks)
            Rl = np.where(np.isfinite(r_leg), r_leg * 1e3, np.nan)
            gl25, _ = ring_means(Zq, xq, cen, pG, Rl, ks_leg)
            cl25, _ = ring_means(Zq, xq, cen, pB, Rl, ks_leg)
            leg = combine([dor(gl25[:, 0], cl25[:, 0])] + [dor(gl25[:, 0], r25[(n, EXCL)]) for n in fixed], P["agg_t"])
            sc, u = hybrid(bio, leg, r_leg[:, 0], None)
            acc["bio"][g].append(bio)
            usel["bio"][g].append(np.zeros(len(q), bool))
            acc["legacy"][g].append(sc)
            usel["legacy"][g].append(u)
            for j, kl in enumerate(KL_GRID):
                loc = combine([dor(gl[:, j], cl[:, j])] + [dor(gl[:, j], rb[(n, EXCL)]) for n in fixed], P["agg_t"])
                for rm in RMAX_GRID:
                    sc, u = hybrid(bio, loc, r_km[:, j], rm)
                    c = cfg_name(kl, rm)
                    acc[c][g].append(sc)
                    usel[c][g].append(u)
            wts[g].append(R.wt[q])
            bio_all[g].append(bio)
            if g in rad:
                rad[g].append(r_km)
    cat = lambda v: np.concatenate(v) if v else np.array([])  # noqa: E731
    W = {g: cat(v) for g, v in wts.items()}
    B = {g: cat(v) for g, v in bio_all.items()}
    out = {}
    for c in CONFIGS:
        s = {g: cat(acc[c][g]) for g in groups}
        u = {g: cat(usel[c][g]).astype(bool) for g in groups}
        a_crop = auc(s["nat"], s["crop"], W["nat"], W["crop"])
        enough_b = np.isfinite(s["built"]).sum() >= s1.MIN_BUILT
        a_built = auc(s["nat"], s["built"], W["nat"], W["built"]) if enough_b else np.nan
        a_tr = np.nanmean([a_crop, a_built]) if np.isfinite([a_crop, a_built]).any() else np.nan
        un, uc = u["nat"], u["crop"]
        row = {"auc_tr": a_tr, "auc_crop": a_crop, "auc_built": a_built,
               "auc_inv_w": auc(s["nat"], s["inv"], W["nat"], W["inv"]) if R.use_inv else np.nan,
               "nat_scored": float(np.isfinite(s["nat"]).mean()) if len(s["nat"]) else 0.0,
               "probe_local": float(np.mean(np.r_[un, uc])) if len(un) + len(uc) else np.nan}
        if un.sum() >= 10 and uc.sum() >= 10 and c != "bio":
            row["auc_crop_loc_hyb"] = auc(s["nat"][un], s["crop"][uc], W["nat"][un], W["crop"][uc])
            row["auc_crop_loc_bio"] = auc(B["nat"][un], B["crop"][uc], W["nat"][un], W["crop"][uc])
        out[c] = row
    rk = {g: cat(v) if v else np.zeros((0, len(KL_GRID))) for g, v in rad.items()}
    ring_cv = {f"k{kl}": {g: float(np.nanmedian(rk[g][:, j])) if np.isfinite(rk[g][:, j]).any() else None
                          for g in rk} for j, kl in enumerate(KL_GRID)}
    return {"bioregion": int(R.b), "use_inv": bool(R.use_inv), "n_stable_min": int(min(n_st)) if n_st else 0,
            "configs": out, "ring_cv_median_km": ring_cv}


# --------------------------------------------------------------------------- plots (J), full-data bioregion-20 model
def local_parts(m, Zq, xq, P, k):
    """Bioregion and per-configuration hybrid scores of queries against a full-data model `m` (nf.build)."""
    pools = {n: Pool(*v) for n, v in m["pools"].items()}
    ren = {"good": "G", "conv": "B", "adj": "A", "niaps": "I"}
    pools = {ren[n]: p for n, p in pools.items()}
    fixed = [n for n in ("A", "I") if n in pools]
    rb = knn_many(pools, Zq, xq, k, (EXCL,))
    bio = combine([dor(rb[("G", EXCL)], rb[(n, EXCL)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])
    ks = np.asarray(KL_GRID, np.int64)
    cen = cell_centre(xq)
    r_km = ring_radius(cen, pools["G"].tr, pools["B"].tr, ks)
    Rm = np.where(np.isfinite(r_km), r_km * 1e3, np.nan)
    gl, gdG = ring_means(Zq, xq, cen, pools["G"], Rm, ks, geo=True)
    cl, gdB = ring_means(Zq, xq, cen, pools["B"], Rm, ks, geo=True)
    r_leg = ring_radius(cen, pools["G"].tr, pools["B"].tr, np.asarray([LEGACY_K], np.int64))
    Rl = np.where(np.isfinite(r_leg), r_leg * 1e3, np.nan)
    gl25, _ = ring_means(Zq, xq, cen, pools["G"], Rl, [LEGACY_K])
    cl25, _ = ring_means(Zq, xq, cen, pools["B"], Rl, [LEGACY_K])
    r25 = knn_many({n: pools[n] for n in fixed}, Zq, xq, LEGACY_K, (EXCL,)) if fixed else {}
    scores = {"bio": (bio, np.zeros(len(Zq), bool))}
    scores["legacy"] = hybrid(bio, combine([dor(gl25[:, 0], cl25[:, 0])] + [dor(gl25[:, 0], r25[(n, EXCL)]) for n in fixed],
                                           P["agg_t"]), r_leg[:, 0], None)
    for j, kl in enumerate(KL_GRID):
        loc = combine([dor(gl[:, j], cl[:, j])] + [dor(gl[:, j], rb[(n, EXCL)]) for n in fixed], P["agg_t"])
        for rm in RMAX_GRID:
            scores[cfg_name(kl, rm)] = hybrid(bio, loc, r_km[:, j], rm)
    return {"scores": scores, "r_km": r_km, "gdG": gdG, "gdB": gdB, "pools": pools, "cen": cen}


def plots_local(C, P, pairs):
    k = int(P["k"])
    res = {c: {} for c in CONFIGS}
    for y in (2022, 2025):
        m = nf.build(C, y, 20, P, C.full20[y], strict=False)
        q = C.plots[y]
        Zq, xq = wrows(q["Xu"], m["w"]), q["xy"]
        L = local_parts(m, Zq, xq, P, k)
        parts = [("all", np.ones(len(xq), bool))]
        for i, pr in enumerate(pairs):
            parts += [(f"outer_{i}", np.isin(q["pf"], pr)), (f"inner_{i}", ~np.isin(q["pf"], pr))]
        for c, (s, u) in L["scores"].items():
            for part, msk in parts:
                cls, efg, ss, ww = q["cls"][msk], q["efg"][msk], s[msk], q["w"][msk]
                v = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
                vw = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)], ww[(efg == t) & (cls == a)],
                          ww[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
                res[c][f"J_{part}_{y}"] = float(np.nanmean(v))
                res[c][f"Jw_{part}_{y}"] = float(np.nanmean(vw))
            res[c][f"plots_scored_{y}"] = float(np.isfinite(s).mean())
            res[c][f"plots_local_{y}"] = float(u.mean())
    return res


# --------------------------------------------------------------------------- old-field locality (full-data pools)
def oldfield_cells(C, P, S2, regions):
    k = int(P["k"])
    rows = []
    for b in regions:
        R = C.R[b]
        Sb = S2[S2.bioregion_id.astype(int) == b]
        if not R.ok or not len(Sb):
            continue
        m = nf.build(C, 2022, b, P, R.full_stats, strict=False)
        if m["n_st"] < max(s1.MIN_STABLE, k):
            continue
        Zq = wrows(unit_rows(Sb[EMB].to_numpy(np.float32)), m["w"])
        xq = Sb[["x", "y"]].to_numpy()
        L = local_parts(m, Zq, xq, P, k)
        pools = L["pools"]
        cen = L["cen"]
        one = np.full((len(xq), 1), FAR)
        _, bG = ring_means(Zq, xq, cen, pools["G"], one, [k], geo=True)
        _, bB = ring_means(Zq, xq, cen, pools["B"], one, [k], geo=True)
        d_bio = 0.5 * (bG[:, 0] + bB[:, 0])
        cols = {"bioregion_id": np.full(len(xq), b), "cell": Sb.cell.to_numpy(), "d_bio": d_bio,
                "loc_bio": np.zeros(len(xq), bool)}
        for j, kl in enumerate(KL_GRID):
            cols[f"r_k{kl}"] = L["r_km"][:, j]
            d_loc = 0.5 * (L["gdG"][:, j] + L["gdB"][:, j])
            for rm in RMAX_GRID:
                c = cfg_name(kl, rm)
                _, u = L["scores"][c]
                cols[f"d_{c}"] = np.where(u, d_loc, d_bio)
                cols[f"loc_{c}"] = u
        _, u = L["scores"]["legacy"]            # legacy ring = the k 25 ring, no cap: same references as k25_rall
        cols["loc_legacy"] = u
        cols["d_legacy"] = np.where(u, cols["d_k25_rall"], d_bio)
        df = pd.DataFrame(cols)
        rows.append(df)
    D = pd.concat(rows, ignore_index=True)
    return D.groupby(["bioregion_id", "cell"], as_index=False).mean(numeric_only=True)   # per cell: mean of its pixels


# --------------------------------------------------------------------------- driver for one bioregion-parameter set
def table(name, P, regions=None):
    t0 = time.time()
    C = nf.Ctx()
    P = {**s1.DEPLOYED, **P, "excl_km": 3.0}
    regs = [b for b in (regions or s1.REGIONS) if C.R[b].ok]
    rows = []
    for b in regs:
        t1 = time.time()
        rows.append(region_local(C, C.R[b], P))
        print(f"  {name} bioregion {b}: {time.time() - t1:.1f} s", flush=True)
    pj = plots_local(C, P, C.ns["plot_pairs"])
    S2 = pd.read_parquet(HERE / "stage2_cells_2022.parquet")
    cells = oldfield_cells(C, P, S2, regs)
    OUT.mkdir(parents=True, exist_ok=True)
    cells.to_parquet(OUT / f"cells_{name}.parquet", index=False)
    res = {"name": name, "params": P, "grid": {"k_local": KL_GRID, "r_max": RMAX_GRID, "legacy_k": LEGACY_K},
           "regions": rows, "plots": pj, "seconds": round(time.time() - t0, 1)}
    (OUT / f"table_{name}.json").write_text(json.dumps(res, default=lambda o: None if o is None else float(o)))
    print(f"{name}: {res['seconds']} s", flush=True)
    return res


if __name__ == "__main__":
    a = sys.argv[1:]
    regions = None
    if "--regions" in a:
        i = a.index("--regions")
        regions = [int(x) for x in a[i + 1].split(",")]
        a = a[:i] + a[i + 2:]
    table(a[0], json.loads(a[1]), regions)
