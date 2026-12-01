"""Stage 1 of the tuning: scores one candidate setting of the bioregion-scope DoR with out-of-fold validation.

One call = one setting. Prints one JSON line (objectives, held-back values, constraints, per-region rows).
This module also holds the building blocks (knn_mean, combine, dor, auc, region, plots_J, the fixed split) that
the evaluators in evaluator_base.py, evaluator_fast.py, evaluator_decisive.py and evaluator.py reuse.

Objectives (all maximised; search set only):
  J        mean of the 3 class-pair AUCs over the 3 thicket types on the SBAPP RF training plots (not in the
           held-back plot folds), bioregion-20 model built from the national sample, mean of 2022 and 2025
  auc_tr   untransformed vs transformed: per bioregion mean of the TWCV-weighted cropland AUC and the
           TWCV-weighted built-up AUC (each built-up point takes the weight of its nearest labelled point;
           built-up only where >= 20 held-out points), median over search bioregions
  auc_inv  untransformed vs core NIAPS (invaded) points (held out), median over search bioregions with a NIAPS term
  auc_adj  untransformed vs held-out adjacent-bioregion near-natural points (20% per fold of those >= 10 km inside
           their bioregion, fixed whatever adj_km is; removed from the pool), median over search bioregions
Out-of-fold design as in workflow/evaluation/crossval_bioregions.py (knndm folds + TWCV weights from its fold
cache, whitener, cropland cut, pools and adjacent selection from the other folds; probes' references within the
exclusion radius removed). Differences from that script: built-up points get the fold of their nearest labelled
point and are held out like cropland (crossval_bioregions.py keeps every built-up point in the pool); random draws
are seeded per (bioregion, fold), not by one shared generator; the k-NN mean is scorer.knn_mean's kernel
(topk_mean_rows). The expert classification points are never read.

Parameters (defaults = DEPLOYED, the setting before tuning): k, shrink (whitener), cut (stability quantile of
cropland iav), old_km (reference pool farther than this from every old field), agg_t (0 = min; t in (0, 1] = power
mean with p = 1 - 51 (1 - t), so t = 1 is the arithmetic mean), adj_km (adjacent-bioregion boundary depth), excl_km
(per-probe exclusion; fixed at 3 in stage 1).
Inputs: the national sample and plot tables (data/points/), results/ecology_bioregions.csv; split.json (fixed
held-back bioregions and plot folds, written on the first call).
Outputs: one "RESULT {...}" JSON line on stdout.
Run: pixi run python workflow/tuning/stage1_bioregion.py '{"k": 15}'   (or --deployed)
Imported by evaluator_base.py and the later evaluators.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

HERE = Path(__file__).resolve().parent
import paths
import scorer  # noqa: E402
import shared  # noqa: E402
from shared import EMB  # noqa: E402
from condition import _kernels  # noqa: E402
from condition.whiten import fit_whitener, unit_rows  # noqa: E402

d25 = paths.load_script("evaluation/crossval_bioregions.py", "d25")
oc = d25.oc

DEPLOYED = {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "agg_t": 0.0, "adj_km": 10.0, "excl_km": 3.0}
REGIONS = [1, 6, 7, 8, 10, 11, 13, 15, 20, 23, 28, 29, 31, 39, 40, 63, 64, 67, 68, 69, 70, 71, 72, 73, 74, 76,
           77, 80, 81, 86, 87]          # bioregions that are reported and can be evaluated
MIN_STABLE, MIN_NIAPS, ADJ_CAP, ADJ_PROBE, MIN_BUILT = 25, 25, 2000, 0.2, 20
ADJ_PROBE_KM = 10.0                     # fixed probe depth (the deployed adjacent depth)
TYPES = ["AridThicket", "MesicThicket", "ValleyThicket"]
PAIRS = [("intact", "severe"), ("intact", "moderate"), ("moderate", "severe")]
SPLIT = HERE / "split.json"
CHUNK = 2048


# --------------------------------------------------------------------------- split (fixed once)
def split():
    """Held-back bioregions (about a quarter, one in four per biome, never 20) and held-back plot folds (2 of 10)."""
    if SPLIT.exists():
        return json.loads(SPLIT.read_text())
    eco = pd.read_csv(paths.RESULTS / "ecology_bioregions.csv")[["bioregion_id", "biome"]]
    eco = eco[eco.bioregion_id.isin(REGIONS) & (eco.bioregion_id != 20)]
    rng = np.random.default_rng([shared.SEED, 1108])
    hold = []
    for _, g in eco.groupby("biome"):
        ids = sorted(g.bioregion_id.tolist())
        n = int(round(len(ids) / 4))
        hold += [int(x) for x in rng.choice(ids, n, replace=False)] if n else []
    d = shared.Data()
    fr = d.folds()
    fold = np.asarray(fr.fold)
    hold_f = sorted(int(x) for x in rng.choice(np.unique(fold), 2, replace=False))
    out = {"hold_bioregions": sorted(hold), "plot_pids": d.plots["pid"].tolist(), "plot_fold": fold.tolist(),
           "hold_plot_folds": hold_f, "note": "fixed 2026-11-08; never changes during the optimisation"}
    SPLIT.write_text(json.dumps(out))
    return out


# --------------------------------------------------------------------------- scoring pieces
def knn_mean(Zq, xyq, Zr, xyr, k, excl):
    """Mean cosine distance to the k nearest refs, refs within `excl` m of the probe removed; NaN if < k remain."""
    out = np.full(len(Zq), np.nan, np.float32)
    if len(Zr) < k or not len(Zq):
        return out
    tr = cKDTree(xyr)
    ZrT = np.ascontiguousarray(np.asarray(Zr, np.float32).T)
    Zq = np.ascontiguousarray(Zq, np.float32)
    for s in range(0, len(Zq), CHUNK):
        q = slice(s, s + CHUNK)
        S = Zq[q] @ ZrT
        n_ex = np.zeros(S.shape[0], np.int64)
        if excl > 0:
            ex = cKDTree(xyq[q]).sparse_distance_matrix(tr, excl, output_type="ndarray")
            if len(ex):
                S[ex["i"], ex["j"]] = -2.0
                n_ex = np.bincount(ex["i"], minlength=S.shape[0])
        r = _kernels.topk_mean_rows(S, k)
        r[(S.shape[1] - n_ex) < k] = np.nan
        out[q] = r
    return out


def combine(T, t):
    """t = 0: min (deployed); else power mean with exponent p = 1 - 51 (1 - t) (t = 1: arithmetic mean)."""
    T = np.stack(T).astype(np.float64)
    if t <= 0:
        return np.min(T, axis=0)
    p = 1.0 - 51.0 * (1.0 - t)
    T = np.maximum(T, 1e-9)
    if abs(p) < 1e-9:
        return np.exp(np.mean(np.log(T), axis=0))
    return np.mean(T ** p, axis=0) ** (1.0 / p)


def dor(mg, mb):
    return mb / (mg + mb + shared.EPS)


def auc(pos, neg, wp=None, wn=None):
    ok_p, ok_n = np.isfinite(pos), np.isfinite(neg)
    if ok_p.sum() < 10 or ok_n.sum() < 10:
        return np.nan
    y = np.r_[np.ones(ok_p.sum(), bool), np.zeros(ok_n.sum(), bool)]
    s = np.r_[pos[ok_p], neg[ok_n]]
    w = None if wp is None else np.r_[wp[ok_p], wn[ok_n]]
    from sklearn.metrics import roc_auc_score
    return float(roc_auc_score(y, s, sample_weight=w))


def adj_select(target, oth, adj, depth_km, rng):
    bid = oth["bioregion_id"].to_numpy().astype(int)
    idx = np.flatnonzero(np.isin(bid, list(adj.get(int(target), set()))) & (oth["core_km"].to_numpy() >= depth_km))
    if len(idx) > ADJ_CAP:
        idx = np.sort(rng.choice(idx, ADJ_CAP, replace=False))
    return idx


def far_rule(d_old_m, old_km):
    d = np.asarray(d_old_m, float)
    return d > old_km * 1000.0 if old_km > 0 else np.ones(len(d), bool)


# --------------------------------------------------------------------------- national out-of-fold separation
def region(b, df, oth_all, oth_u, adj, P):
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    built = (role == "bad") & ~crop
    if good.sum() < oc.MIN_LAB or crop.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND:
        return None
    X, xy = df[EMB].to_numpy(np.float32), df[["x", "y"]].to_numpy()
    keep_o = (oth_all["bioregion_id"] != b).to_numpy()
    oth = oth_all[keep_o].reset_index(drop=True)
    Xo_u, xyo = oth_u[keep_o], oth[["x", "y"]].to_numpy()
    X_u = unit_rows(X)
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    lab = np.flatnonzero(good | crop)
    fr_fold, fr_k, _, tw = d25.folds_and_weights(str(b), xy[lab], xy[aband])
    fold = np.full(len(df), -1)
    fold[lab] = fr_fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw
    bi = np.flatnonzero(built)
    if len(bi):                         # built-up borrows the fold and TWCV weight of its nearest labelled point
        nn = cKDTree(xy[lab]).query(xy[bi])[1]
        fold[bi] = fr_fold[nn]
        wt[bi] = tw[nn]
    iav = df["iav"].to_numpy(float)
    far = far_rule(df["d_old_m"], P["old_km"])
    gi = np.flatnonzero(good & ~core)
    nat_probe = np.zeros(len(df), bool)
    nat_probe[gi if len(gi) <= oc.PROBE_CAP else
              np.random.default_rng([shared.SEED, b, 1]).choice(gi, oc.PROBE_CAP, replace=False)] = True
    use_inv = int(core.sum()) >= MIN_NIAPS
    acc = {x: [] for x in ("nat", "nat_w", "crop", "crop_w", "built", "built_w", "inv", "adj")}
    n_st = []
    for f in range(fr_k):
        W = fit_whitener(X[(good | aband) & (fold != f)], shrink=float(P["shrink"]), seed=shared.SEED)
        Z, Zo = unit_rows((X_u - W.mu) @ W.W), unit_rows((Xo_u - W.mu) @ W.W)
        # adjacent probes: 20% of the adjacent naturals at least ADJ_PROBE_KM inside their bioregion, drawn
        # independently of adj_km so the pool depth cannot make the test easier
        cand = adj_select(b, oth, adj, ADJ_PROBE_KM, np.random.default_rng([shared.SEED, b, f, 3]))
        ia_probe = cand[np.random.default_rng([shared.SEED, b, f, 4]).random(len(cand)) < ADJ_PROBE]
        rng = np.random.default_rng([shared.SEED, b, f, 2])
        ia = adj_select(b, oth, adj, P["adj_km"], rng)
        ia_pool = np.setdiff1d(ia, ia_probe)
        G = np.flatnonzero(good & (fold != f))
        st = G[(iav[G] <= np.nanquantile(iav[crop & (fold != f)], P["cut"])) & far[G]]
        n_st.append(len(st))
        if len(st) < max(MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((crop | built) & (fold != f))
        cn = np.flatnonzero(core & (fold != f))

        def score(Zq, xyq):
            mG = knn_mean(Zq, xyq, Z[st], xy[st], k, excl)
            T = [dor(mG, knn_mean(Zq, xyq, Z[Bi], xy[Bi], k, excl))]
            if len(ia_pool) >= k:
                T.append(dor(mG, knn_mean(Zq, xyq, Zo[ia_pool], xyo[ia_pool], k, excl)))
            if use_inv and len(cn) >= k:
                T.append(dor(mG, knn_mean(Zq, xyq, Z[cn], xy[cn], k, excl)))
            return combine(T, P["agg_t"])

        for name, m in (("nat", nat_probe), ("crop", crop), ("built", built), ("inv", core if use_inv else None)):
            if m is None:
                continue
            q = np.flatnonzero(m & (fold == f))
            if len(q):
                acc[name].append(score(Z[q], xy[q]))
                if name in ("nat", "crop", "built"):
                    acc[f"{name}_w"].append(wt[q])
        if len(ia_probe) and len(ia_pool) >= k:
            acc["adj"].append(score(Zo[ia_probe], xyo[ia_probe]))
    c = {x: (np.concatenate(v) if v else np.array([])) for x, v in acc.items()}
    a_crop = auc(c["nat"], c["crop"], c["nat_w"], c["crop_w"])
    enough_b = np.isfinite(c["built"]).sum() >= MIN_BUILT
    a_built = auc(c["nat"], c["built"], c["nat_w"], c["built_w"]) if enough_b else np.nan
    a_tr = np.nanmean([a_crop, a_built]) if np.isfinite([a_crop, a_built]).any() else np.nan
    return {"bioregion": int(b), "auc_crop": a_crop, "auc_built": a_built, "auc_tr": a_tr,
            "auc_built_unw": auc(c["nat"], c["built"]) if enough_b else np.nan,
            "auc_inv": auc(c["nat"], c["inv"]), "auc_adj": auc(c["nat"], c["adj"]),
            "auc_crop_unw": auc(c["nat"], c["crop"]),
            "nat_scored": float(np.isfinite(c["nat"]).mean()) if len(c["nat"]) else 0.0,
            "n_stable_min": int(min(n_st)) if n_st else 0, "n_built": int(np.isfinite(c["built"]).sum())}


# --------------------------------------------------------------------------- thicket training plots
def model20(N, P):
    """The bioregion-20 model of scorer.build with the candidate parameters (all references, no folds)."""
    k = int(P["k"])
    df = N[N["bioregion_id"] == 20].reset_index(drop=True)
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband, bad = role == "good", role == "unlabelled", role == "bad"
    w = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), shrink=float(P["shrink"]), seed=shared.SEED)
    Z, xy = unit_rows((unit_rows(df[EMB].to_numpy(np.float32)) - w.mu) @ w.W), df[["x", "y"]].to_numpy()
    iav = df["iav"].to_numpy(float)
    st = good & (iav <= np.nanquantile(iav[crop], P["cut"])) & far_rule(df["d_old_m"], P["old_km"])
    oth = N[(N["role"] == "good") & (N["bioregion_id"] != 20)].reset_index(drop=True)
    Zo = unit_rows((unit_rows(oth[EMB].to_numpy(np.float32)) - w.mu) @ w.W)
    ia = adj_select(20, oth, N.attrs["adj"], P["adj_km"], np.random.default_rng([shared.SEED, 20]))
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    pools = {"good": (Z[st], xy[st]), "conv": (Z[bad], xy[bad])}
    if len(ia) >= k:
        pools["adj"] = (Zo[ia], oth[["x", "y"]].to_numpy()[ia])
    if core.sum() >= MIN_NIAPS:
        pools["niaps"] = (Z[core], xy[core])
    return w, pools, int(st.sum())


def plots_J(P, sp, pairs=None):
    """J on the search / held-back plot folds; with `pairs` (list of fold-id lists, nested evaluation) also J on
    each pair (J_outer_<i>_<y>) and on all other folds (J_inner_<i>_<y>)."""
    k, excl = int(P["k"]), P["excl_km"] * 1000.0
    pl = pd.read_parquet(paths.POINTS / "points.parquet", columns=["pid", "set", "cls", "efg", "x", "y"])
    pl = pl[pl["set"] == "plot"].reset_index(drop=True)
    pl["efg"] = pl["efg"].fillna("NA")
    fmap = dict(zip(sp["plot_pids"], sp["plot_fold"]))
    pl["hold"] = pl["pid"].map(fmap).isin(sp["hold_plot_folds"])
    out, Ns = {}, {}
    for y in (2022, 2025):
        N = scorer.national(y)
        Ns[y] = N
        w, pools, n_st = model20(N, P)
        q = pl.merge(pd.read_parquet(paths.POINTS / f"emb_{y}.parquet"), on="pid", how="inner")
        Zq = unit_rows((unit_rows(q[EMB].to_numpy(np.float32)) - w.mu) @ w.W)
        xq = q[["x", "y"]].to_numpy()
        mG = knn_mean(Zq, xq, *pools["good"], k, excl)
        T = [dor(mG, knn_mean(Zq, xq, *pools[t], k, excl)) for t in ("conv", "adj", "niaps") if t in pools]
        s = combine(T, P["agg_t"])
        parts = [("search", ~q["hold"].to_numpy()), ("hold", q["hold"].to_numpy())]
        if pairs:
            pf = q["pid"].map(fmap).to_numpy()
            for i, pr in enumerate(pairs):
                parts += [(f"outer_{i}", np.isin(pf, pr)), (f"inner_{i}", ~np.isin(pf, pr))]
        for part, m in parts:
            cls, efg, ss = q["cls"].to_numpy()[m], q["efg"].to_numpy()[m], s[m]
            v = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)]) for t in TYPES for a, bb in PAIRS]
            out[f"J_{part}_{y}"] = float(np.nanmean(v))
        out[f"plots_scored_{y}"] = float(np.isfinite(s).mean())
        out[f"n_stable20_{y}"] = n_st
    return out, Ns


def evaluate(P):
    t0 = time.time()
    P = {**DEPLOYED, **P}
    sp = split()
    pj, Ns = plots_J(P, sp)
    N = Ns[2022]
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    oth_u = unit_rows(oth_all[EMB].to_numpy(np.float32))
    rows = []
    for b in REGIONS:
        r = region(b, N[N["bioregion_id"] == b].reset_index(drop=True), oth_all, oth_u, N.attrs["adj"], P)
        if r:
            r["hold"] = b in sp["hold_bioregions"]
            rows.append(r)
    R = pd.DataFrame(rows)
    S, H = R[~R["hold"]], R[R["hold"]]
    med = lambda d, c: float(d[c].median()) if d[c].notna().any() else float("nan")  # noqa: E731
    obj = {"J": float(np.mean([pj["J_search_2022"], pj["J_search_2025"]])),
           "auc_tr": med(S, "auc_tr"), "auc_inv": med(S, "auc_inv"), "auc_adj": med(S, "auc_adj")}
    hold = {"J": float(np.mean([pj["J_hold_2022"], pj["J_hold_2025"]])),
            "auc_tr": med(H, "auc_tr"), "auc_inv": med(H, "auc_inv"), "auc_adj": med(H, "auc_adj")}
    cons = {"plots_scored": min(pj["plots_scored_2022"], pj["plots_scored_2025"]),
            "nat_scored_min": float(S["nat_scored"].min()), "n_regions": int(len(S)),
            "auc_tr_min": float(S["auc_tr"].min()), "auc_crop_med": med(S, "auc_crop"),
            "auc_built_med": med(S, "auc_built"), "auc_built_unw_med": med(S, "auc_built_unw")}
    return {"params": P, "objectives": obj, "holdout": hold, "constraints": cons, "plots": pj,
            "regions": R.replace({np.nan: None}).to_dict("records"), "seconds": round(time.time() - t0, 1)}


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "--deployed"
    P = {} if arg == "--deployed" else json.loads(Path(arg).read_text() if arg.endswith(".json") else arg)
    res = evaluate(P)
    print("RESULT " + json.dumps(res, default=float))
