"""v8 experiment 14: the axis and the DoR under the reference-sampling options of
the project they come from (Geethen_forests/condition/research, E49-E56, and the
kystlynghei comparison it borrowed the axis from).

Argument check first (see FINDINGS section 11). Both projects share: unit rows,
shrunk whitening (lambda 0.2) then unit rows again; DoR = m_bad / (m_good + m_bad)
with k = 25 cosine distances; axis = unit(unit(mean G) - unit(mean B)) in that
space, anchors at the MEDIAN projection of each pool, unclipped
(forest `AXIS = dict(estimator="axis", axis_anchor="median", axis_clip=False)`);
3 km exclusion. Differences tested here:

  whitener  forest: fitted on UNLABELLED pixels only; v8: natural (= the good
            pool) + abandoned points. Also the forest E53 protocol: fitted on the
            other half of the domain (west/east at the median easting).
  pool size forest caps the good pool (60 px per donor, 2,000 global) and the bad
            pool (300 per probe); v8 uses every point (34,155 good, 4,017 bad).
  draw      forest E49/E50: nearest n donors / random n within 50 km / random n
            anywhere / all within 50 km / global. Here a donor is a point.
  bad pool  forest E51: the probe's own 3-8 km ring / random subsets / pooled.
  rows      forest E56: feature-space coverage sampling (k-means, keep the row
            nearest each centre), trimming the farthest 10 / 25% from the centroid.
  hold-out  forest E52: exclusion radius 3 / 10 / 25 km.
Each on the plain pools (all natural vs converted) and, for the main draws, on the
stability pools (stable quarter vs converted + 10% most variable naturals).
Random draws: mean and sd over seeds. Scored on the 2,353 training plots and
1,500 cropland probes; no plot labels in any reference.
Output: v8/results/sampling.json
Run:    pixi run python v8/14_sampling.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import lib
from lib import EMB, K, EXCL_M, metrics

sys.path.insert(0, str(lib.HERE.parent / "pipeline" / "src"))
from condition.whiten import fit_whitener      # noqa: E402

OUT = lib.HERE / "results"
SEEDS = (42, 1, 2, 3, 4)
LOCAL_SEEDS = (42, 1, 2)
MAX_M = 50_000.0
RING = (3_000.0, 8_000.0)
KEEP = ("auc_is", "auc_im", "auc_ms", "rho3", "bacc3", "auc_int_vs_conv", "auc_sev_vs_conv")


# --------------------------------------------------------------------------- scorers
def kmean(D, k=K):
    if D.shape[0] < k:
        return np.nan
    return float(np.partition(D, k - 1)[:k].mean())


def axis_one(z, G, B):
    """Forest `axis_score` (median anchors, unclipped) for one probe."""
    gc, bc = lib.unit(G.mean(0)), lib.unit(B.mean(0))
    w = gc - bc
    nw = np.linalg.norm(w)
    if nw < 1e-8:
        return np.nan
    w = w / nw
    a_g, a_b = np.median(G @ w), np.median(B @ w)
    if not a_g - a_b > lib.MIN_GAP:
        return np.nan
    return float((z @ w - a_b) / (a_g - a_b))


def global_scores(Zq, xyq, G, xyg, B, xyb, excl=EXCL_M):
    """DoR (k-mean, refs within `excl` of the probe dropped) and axis / LDA with the
    same exclusion applied to every fitted component (lib.axis_global)."""
    exg = cKDTree(xyg).query_ball_point(xyq, excl)
    exb = cKDTree(xyb).query_ball_point(xyq, excl)
    mg, mb = lib.knn_global(Zq, G, exg), lib.knn_global(Zq, B, exb)
    return {"dor": mb / (mg + mb + lib.EPS),
            "axis": lib.axis_global(Zq, G, B, exg, exb, "axis"),
            "lda": lib.axis_global(Zq, G, B, exg, exb, "lda")}


def local_scores(Zq, xyq, G, xyg, B, xyb, pick, n, bad, rng):
    """Per-probe pools. Good: `pick` in nearest / random (within 50 km) / anywhere
    (random over the whole pool) / all (within 50 km), 3 km excluded. Bad: pooled
    (every converted point, 3 km excluded) or ring (converted points 3-8 km away)."""
    tg, tb = cKDTree(xyg), cKDTree(xyb)
    out = {s: np.full(len(Zq), np.nan, np.float32) for s in ("dor", "axis")}
    allg = np.arange(len(G))
    for i in range(len(Zq)):
        if pick == "anywhere":
            near = set(tg.query_ball_point(xyq[i], EXCL_M))
            cand = rng.choice(len(G), min(n + len(near), len(G)), replace=False)
            gi = np.array([j for j in cand if j not in near][:n])
        else:
            cand = np.asarray(tg.query_ball_point(xyq[i], MAX_M), int)
            d = np.hypot(*(xyg[cand] - xyq[i]).T)
            cand, d = cand[d > EXCL_M], d[d > EXCL_M]
            if pick == "nearest":
                gi = cand[np.argsort(d, kind="stable")[:n]]
            elif pick == "random":
                gi = cand if len(cand) <= n else rng.choice(cand, n, replace=False)
            elif pick == "all":
                gi = cand
            else:
                raise ValueError(pick)
        if bad == "ring":
            cb = np.asarray(tb.query_ball_point(xyq[i], RING[1]), int)
            bi = cb[np.hypot(*(xyb[cb] - xyq[i]).T) > RING[0]]
        else:
            ex = tb.query_ball_point(xyq[i], EXCL_M)
            bi = np.setdiff1d(np.arange(len(B)), ex) if ex else np.arange(len(B))
        if len(gi) < K or len(bi) < K:
            continue
        z = Zq[i]
        Gi, Bi = G[gi], B[bi]
        m_g, m_b = kmean(1 - Gi @ z), kmean(1 - Bi @ z)
        out["dor"][i] = m_b / (m_g + m_b + lib.EPS)
        out["axis"][i] = axis_one(z, Gi, Bi)
    del allg
    return out


# --------------------------------------------------------------------------- row selection
def fscs(Z, n, seed):
    """Feature-space coverage sampling (forest E56): k-means into n clusters in the
    whitened space, keep the observed row nearest each centre."""
    from sklearn.cluster import MiniBatchKMeans
    km = MiniBatchKMeans(n_clusters=n, n_init=1, random_state=seed, batch_size=4096,
                         max_iter=50).fit(Z)
    C = km.cluster_centers_
    D = (Z ** 2).sum(1)[:, None] - 2 * Z @ C.T + (C ** 2).sum(1)[None, :]
    return np.unique(np.argmin(D, axis=0))


def trimmed(Z, frac):
    c = lib.unit(Z.mean(0))
    d = 1.0 - Z @ c
    return np.sort(np.argsort(d, kind="stable")[: max(int(round(len(Z) * (1 - frac))), 1)])


# --------------------------------------------------------------------------- main
def main():
    t0 = time.time()
    d = lib.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    Zq0, xyq = d.probes()
    st = -d.good["iav"].to_numpy()
    hi = np.flatnonzero(st >= np.quantile(st, 0.75))
    lo = np.flatnonzero(st <= np.quantile(st, 0.10))

    def ev(v):
        m = metrics(d.cls, v[:n_plot], v[n_plot:])
        m["bacc3"] = lib.ordinal_bacc(d.cls, v[:n_plot], fold, xy=d.xy_p)
        return {k: float(m[k]) for k in KEEP} | {"coverage": float(np.isfinite(v[:n_plot]).mean())}

    cache = OUT / "sampling_partial.json"
    res = json.loads(cache.read_text()) if cache.exists() else {}

    def have(name, pools):
        return any(k.startswith(f"{pools} | {name} | ") for k in res)

    def record(name, draws, pools):
        """draws: list of {scorer: scores}; mean / sd over draws."""
        for sc in draws[0]:
            e = [ev(x[sc]) for x in draws]
            r = {k: round(float(np.mean([x[k] for x in e])), 4) for k in e[0]}
            if len(e) > 1:
                r["rho3_sd"] = round(float(np.std([x["rho3"] for x in e])), 4)
                r["auc_is_sd"] = round(float(np.std([x["auc_is"] for x in e])), 4)
            r["n_draws"] = len(e)
            res[f"{pools} | {name} | {sc}"] = r
        msg = "  ".join(f"{sc} {res[f'{pools} | {name} | {sc}']['rho3']:.3f}" for sc in draws[0])
        print(f"{pools:6s} {name:38s} rho3: {msg}   ({time.time() - t0:.0f}s)", flush=True)
        cache.write_text(json.dumps(res, indent=1))

    POOLS = {"plain": (np.arange(len(d.Zg)), None),
             "stable": (np.setdiff1d(hi, lo), lo)}

    def pools(kind, Zg, Zb):
        gi, ui = POOLS[kind]
        G, xg = Zg[gi], d.xy_g[gi]
        if ui is None:
            return G, xg, Zb, d.xy_b
        return G, xg, np.vstack([Zb, Zg[ui]]), np.vstack([d.xy_b, d.xy_g[ui]])

    # ---- whitener ---------------------------------------------------------
    P = d.P
    nat = P["set"] == "national"
    W_aband = fit_whitener(P.loc[nat & (P["role"] == "unlabelled"), EMB].to_numpy(np.float32), seed=lib.SEED)
    for wname, W in (("natural + abandoned (v8)", d.W), ("abandoned only (forest rule)", W_aband)):
        Zq, Zg, Zb = W(np.vstack([d.plots[EMB], d.bad.loc[d.conv_probe, EMB]]).astype(np.float32)), \
            W(d.good[EMB].to_numpy(np.float32)), W(d.bad[EMB].to_numpy(np.float32))
        for kind in POOLS:
            G, xg, B, xb = pools(kind, Zg, Zb)
            record(f"whitener: {wname}", [global_scores(Zq, xyq, G, xg, B, xb)], kind)
    # out of fold: west / east halves at the median plot easting (forest E53)
    cut = np.median(d.xy_p[:, 0])
    half_q = xyq[:, 0] > cut
    dom = nat & P["role"].isin(["good", "unlabelled"])
    for kind in POOLS:
        v = {s: np.full(len(xyq), np.nan) for s in ("dor", "axis", "lda")}
        for h in (False, True):
            other = dom & ((P["x"] > cut) != h)
            W = fit_whitener(P.loc[other, EMB].to_numpy(np.float32), seed=lib.SEED)
            Zq = W(np.vstack([d.plots[EMB], d.bad.loc[d.conv_probe, EMB]]).astype(np.float32))
            G, xg, B, xb = pools(kind, W(d.good[EMB].to_numpy(np.float32)), W(d.bad[EMB].to_numpy(np.float32)))
            m = half_q == h
            o = global_scores(Zq[m], xyq[m], G, xg, B, xb)
            for s in v:
                v[s][m] = o[s]
        record("whitener: other half (forest E53)", [v], kind)

    Zq, Zg, Zb = Zq0, d.Zg, d.Zb
    # ---- pool size (global random caps) and row selection -------------------
    for kind in POOLS:
        G, xg, B, xb = pools(kind, Zg, Zb)
        for ng, nb in ((500, 300), (2000, 300), (2000, None), (8000, None), (None, 300), (None, 1000)):
            if ng is None and nb is None:
                continue
            draws = []
            for s in SEEDS:
                r = np.random.default_rng(s)
                gi = np.arange(len(G)) if ng is None or ng >= len(G) else r.choice(len(G), ng, replace=False)
                bi = np.arange(len(B)) if nb is None or nb >= len(B) else r.choice(len(B), nb, replace=False)
                draws.append(global_scores(Zq, xyq, G[gi], xg[gi], B[bi], xb[bi]))
            record(f"cap: good {ng or 'all'} / bad {nb or 'all'}", draws, kind)
        for n in (500, 2000):
            draws = []
            for s in SEEDS[:3]:
                gi = fscs(G.astype(np.float64), n, s)
                draws.append(global_scores(Zq, xyq, G[gi], xg[gi], B, xb))
            record(f"rows: coverage sample {n} (fscs)", draws, kind)
        for f in (0.10, 0.25):
            gi = trimmed(G.astype(np.float64), f)
            record(f"rows: trim outer {int(f * 100)}% of good", [global_scores(Zq, xyq, G[gi], xg[gi], B, xb)], kind)
            gi, bi = trimmed(G.astype(np.float64), f), trimmed(B.astype(np.float64), f)
            record(f"rows: trim outer {int(f * 100)}% of both", [global_scores(Zq, xyq, G[gi], xg[gi], B[bi], xb[bi])], kind)
        # ---- hold-out radius (forest E52) --------------------------------
        for km in (10, 25):
            record(f"exclusion {km} km", [global_scores(Zq, xyq, G, xg, B, xb, excl=km * 1000.0)], kind)
        record("global, all (current)", [global_scores(Zq, xyq, G, xg, B, xb)], kind)

    # ---- per-probe draws (forest E49/E50/E51) -------------------------------
    LOCAL = [("nearest 100", "nearest", 100, "pooled"), ("nearest 500", "nearest", 500, "pooled"),
             ("nearest 1920 (v8 local)", "nearest", 1920, "pooled"),
             ("random 500 within 50 km", "random", 500, "pooled"),
             ("random 2000 within 50 km", "random", 2000, "pooled"),
             ("random 2000 anywhere", "anywhere", 2000, "pooled"),
             ("all within 50 km", "all", 0, "pooled"),
             ("nearest 1920, bad = own 3-8 km ring", "nearest", 1920, "ring"),
             ("all within 50 km, bad = own 3-8 km ring", "all", 0, "ring")]
    for kind in POOLS:
        G, xg, B, xb = pools(kind, Zg, Zb)
        for name, pick, n, bad in LOCAL:
            if have(f"local: {name}", kind):
                continue
            seeds = LOCAL_SEEDS if pick in ("random", "anywhere") else (42,)
            draws = [local_scores(Zq, xyq, G, xg, B, xb, pick, n, bad, np.random.default_rng(s)) for s in seeds]
            record(f"local: {name}", draws, kind)

    (OUT / "sampling.json").write_text(json.dumps(res, indent=1))
    df = pd.DataFrame(res).T
    with pd.option_context("display.width", 250, "display.max_rows", 300):
        print(df[["rho3", "auc_is", "auc_sev_vs_conv", "bacc3", "coverage"] +
                 [c for c in ("rho3_sd",) if c in df]].to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
