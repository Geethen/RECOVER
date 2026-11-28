"""v8 experiment 12: natural points from the CORES of other bioregions as a bad end.

09b / 08 added other-bioregion natural points (within 50 km, or a random draw)
to the converted pool. Points near a boundary can be transitional vegetation
that looks like this bioregion's own naturals, so here the other-bioregion
points are taken only from bioregion cores, and the selection is varied:

  depth   distance from the point to the nearest pixel of a different
          bioregion (bioregions_30m.tif at ~1 km): >= 0 / 5 / 10 / 20 / 40 km (azonal units and
          patches < 25 km2 are not edges)
  which   all other bioregions / adjacent ones (share a boundary) / the 3 most
          similar (natural centroid, cosine, whitened) / non-adjacent ones
  amount  500 / 2,000 (default) / 5,000 points
  hard    random / the half most similar to this bioregion's natural centroid
          ("hard") / the least similar half ("easy")
  mode    pool  added to the converted pool (one bad end)
          min   separate end-member: score = min(DoR vs converted, DoR vs other),
                so other-bioregion naturals only pull down points that look more
                like another ecosystem than like converted land
  plus    with the stability rules (stable quarter vs converted + 10% most
          variable naturals) and in the two-stage score

Judged two ways, no plot labels in any reference:
  thicket   the 2,353 training plots + 1,500 cropland probes (as 01 / 09b)
  national  natural vs cropland per bioregion, out of fold (knndm, TWCV
            weights), as 08 -- DoR only
Output: v8/results/other_cores_thicket.json, other_cores_bioregions.parquet
Run:    pixi run python v8/12_other_cores.py
"""
from __future__ import annotations

import json
import sys
import time

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.stats import wilcoxon

import lib
from lib import EMB, K, EXCL_M, metrics

sys.path.insert(0, str(lib.HERE.parent / "pipeline" / "src"))
from condition.folds import knndm_folds        # noqa: E402
from condition.whiten import fit_whitener      # noqa: E402
import knndm                                   # noqa: E402

OUT = lib.HERE / "results"
RASTER = lib.HERE.parents[2] / "data" / "bioregions_30m.tif"
CORE_CACHE = lib.HERE / "data" / "bioregion_core_1km.npz"
FACTOR = 33                    # 30 m -> ~1 km
AZONAL = [13, 17, 23, 28, 32]  # zonal & intrazonal forests, azonal forests, alluvial, inland saline, seashore
MIN_PATCH = 25                 # cells (~25 km2)
PROBE_CAP = 6_000
MIN_LAB, MIN_ABAND = 40, 20


# --------------------------------------------------------------------------- cores
def core_grid():
    """Per bioregion: distance (km) from each ~1 km cell to the nearest cell of a
    DIFFERENT bioregion (no-data / outside SA does not count as a boundary)."""
    if CORE_CACHE.exists():
        z = np.load(CORE_CACHE)
        return z["R"], z["D"], z["ids"], tuple(z["tf"])
    with rasterio.open(RASTER) as s:
        h, w = s.height // FACTOR, s.width // FACTOR
        R = s.read(1, out_shape=(h, w), resampling=Resampling.mode)
        tf = s.transform * s.transform.scale(s.width / w, s.height / h)
    px_km = abs(tf.a) / 1000
    ids = np.array([i for i in np.unique(R) if i != 0])
    # boundaries are with ZONAL neighbours only: azonal units (forests, alluvial,
    # inland saline, seashore) are strips and inclusions inside every bioregion,
    # and so are patches of any unit under MIN_PATCH km2; neither counts as an edge
    Rz = np.where(np.isin(R, AZONAL), 0, R)
    for b in ids:
        lab, n = ndimage.label(Rz == b)
        if n:
            small = np.flatnonzero(np.bincount(lab.ravel())[1:] < MIN_PATCH) + 1
            Rz[np.isin(lab, small)] = 0
    D = np.zeros((len(ids), h, w), np.float32)
    for j, b in enumerate(ids):
        other = (Rz != b) & (Rz != 0)
        D[j] = ndimage.distance_transform_edt(~other) * px_km
    tfa = (tf.a, tf.b, tf.c, tf.d, tf.e, tf.f)
    np.savez_compressed(CORE_CACHE, R=R, D=D, ids=ids, tf=np.array(tfa))
    return R, D, ids, tfa


def adjacency(R, ids):
    adj = {int(b): set() for b in ids}
    for a, b in ((R[:, :-1], R[:, 1:]), (R[:-1, :], R[1:, :])):
        m = (a != b) & (a != 0) & (b != 0)
        for x, y in set(zip(a[m].tolist(), b[m].tolist())):
            adj[x].add(y)
            adj[y].add(x)
    return adj


def core_km(df, R, D, ids, tf):
    """Distance from each point to the nearest cell of another bioregion than its own."""
    a, _, c, _, e, f = tf
    col = np.clip(((df["x"].to_numpy() - c) / a).astype(int), 0, R.shape[1] - 1)
    row = np.clip(((df["y"].to_numpy() - f) / e).astype(int), 0, R.shape[0] - 1)
    pos = {int(b): j for j, b in enumerate(ids)}
    j = np.array([pos.get(int(b), -1) for b in df["bioregion_id"].to_numpy()])
    out = np.full(len(df), np.nan, np.float32)
    ok = j >= 0
    out[ok] = D[j[ok], row[ok], col[ok]]
    return out


# --------------------------------------------------------------------------- kNN parts
def topk(Zq, xyq, Zr, xyr, k=K, chunk=512):
    """Sorted k smallest cosine distances per probe (refs within 3 km excluded);
    NaN-padded rows when fewer than k valid refs."""
    out = np.full((len(Zq), k), np.inf, np.float32)
    if len(Zr) == 0:
        return out
    ex = cKDTree(xyr).query_ball_point(xyq, EXCL_M)
    ZrT = np.ascontiguousarray(Zr.T)
    kk = min(k, len(Zr))
    for s in range(0, len(Zq), chunk):
        S = Zq[s:s + chunk] @ ZrT
        for i, e in enumerate(ex[s:s + chunk]):
            if e:
                S[i, e] = -2.0
        top = -np.partition(-S, kk - 1, axis=1)[:, :kk]
        dd = np.sort(1.0 - top, axis=1)
        dd[dd >= 2.5] = np.inf
        out[s:s + chunk, :kk] = dd
    return out


def mk(*parts):
    """Mean of the k smallest distances over the union of pools."""
    d = np.sort(np.hstack(parts), axis=1)[:, :K]
    m = d.mean(axis=1)
    m[~np.isfinite(m)] = np.nan
    return m


def dor(mg, mb):
    return mb / (mg + mb + lib.EPS)


# --------------------------------------------------------------------------- selections
SPECS = {
    # name: (depth_km, which, cap, hard, mode)
    "D0_all":        (0, "all", 2000, None, "pool"),
    "D5_all":        (5, "all", 2000, None, "pool"),
    "D10_all":       (10, "all", 2000, None, "pool"),
    "D20_all":       (20, "all", 2000, None, "pool"),
    "D40_all":       (40, "all", 2000, None, "pool"),
    "D0_adj":        (0, "adj", 2000, None, "pool"),
    "D10_adj":       (10, "adj", 2000, None, "pool"),
    "D20_adj":       (20, "adj", 2000, None, "pool"),
    "D10_sim3":      (10, "sim3", 2000, None, "pool"),
    "D20_sim3":      (20, "sim3", 2000, None, "pool"),
    "D10_nonadj":    (10, "nonadj", 2000, None, "pool"),
    "D20_nonadj":    (20, "nonadj", 2000, None, "pool"),
    "D10_all_n500":  (10, "all", 500, None, "pool"),
    "D10_all_n5000": (10, "all", 5000, None, "pool"),
    "D10_all_hard":  (10, "all", 2000, "hard", "pool"),
    "D10_all_easy":  (10, "all", 2000, "easy", "pool"),
    "D10_adj_easy":  (10, "adj", 2000, "easy", "pool"),
    "D20_nonadj_easy": (20, "nonadj", 2000, "easy", "pool"),
    "D0_all_min":    (0, "all", 2000, None, "min"),
    "D10_all_min":   (10, "all", 2000, None, "min"),
    "D10_adj_min":   (10, "adj", 2000, None, "min"),
    "D20_sim3_min":  (20, "sim3", 2000, None, "min"),
    "D10_adj_hard_min": (10, "adj", 2000, "hard", "min"),
}
WITH_STAB = ["D10_all", "D20_all", "D10_adj", "D20_sim3", "D10_all_easy", "D20_nonadj_easy",
             "D10_all_min", "D10_adj_min", "D20_sim3_min"]


def select_other(target, Zt_nat, oth, Zo, adj, rng):
    """Indices into `oth` for every spec, for target bioregion `target`."""
    bid = oth["bioregion_id"].to_numpy().astype(int)
    cz = lib.unit(Zt_nat.mean(0))
    sim_pt = Zo @ cz
    cents = {b: lib.unit(Zo[bid == b].mean(0)) @ cz for b in np.unique(bid) if (bid == b).sum() >= 20}
    sim3 = set(sorted(cents, key=cents.get, reverse=True)[:3])
    nb = adj.get(int(target), set())
    sets = {"all": np.ones(len(oth), bool), "adj": np.isin(bid, list(nb)),
            "sim3": np.isin(bid, list(sim3)), "nonadj": ~np.isin(bid, list(nb))}
    ck = oth["core_km"].to_numpy()
    out, info = {}, {}
    for name, (dep, which, cap, hard, _) in SPECS.items():
        idx = np.flatnonzero(sets[which] & (ck >= dep))
        if hard is not None and len(idx) >= 2:
            med = np.median(sim_pt[idx])
            idx = idx[sim_pt[idx] >= med] if hard == "hard" else idx[sim_pt[idx] < med]
        if len(idx) > cap:
            idx = np.sort(rng.choice(idx, cap, replace=False))
        out[name] = idx
        info[name] = {"n": int(len(idx)), "bioregions": sorted(np.unique(bid[idx]).tolist())}
    info["_adjacent"] = sorted(int(b) for b in nb)
    info["_sim3"] = sorted(int(b) for b in sim3)
    return out, info


def score_all(Zq, xyq, Zg, xyg, Zb, xyb, st, Zo, xyo, sel):
    """Every rule's DoR for one set of probes. `st` = stability of the good pool
    (higher = more stable); the stability rules use the stable quarter as good
    and add the 10% most variable naturals to the bad end."""
    lo = st <= np.nanquantile(st, 0.10)
    hi = st >= np.nanquantile(st, 0.75)
    tG, tGs = topk(Zq, xyq, Zg, xyg), topk(Zq, xyq, Zg[hi], xyg[hi])
    tB, tU = topk(Zq, xyq, Zb, xyb), topk(Zq, xyq, Zg[lo], xyg[lo])
    mG, mGs, mB, mBU = mk(tG), mk(tGs), mk(tB), mk(tB, tU)
    out = {"baseline": dor(mG, mB), "S": dor(mGs, mBU)}
    for name, idx in sel.items():
        if len(idx) < K:
            continue
        tO = topk(Zq, xyq, Zo[idx], xyo[idx])
        mode = SPECS[name][4]
        if mode == "pool":
            out[name] = dor(mG, mk(tB, tO))
            if name in WITH_STAB:
                out["S+" + name] = dor(mGs, mk(tB, tU, tO))
        else:
            mO = mk(tO)
            out[name] = np.fmin(dor(mG, mB), dor(mG, mO))
            if name in WITH_STAB:
                out["S+" + name] = np.fmin(dor(mGs, mBU), dor(mGs, mO))
    return out


# --------------------------------------------------------------------------- thicket
def thicket(oth_all, adj, rng):
    import importlib.util
    spec8 = importlib.util.spec_from_file_location("gb", lib.HERE / "08_good_vs_bad.py")
    gb = importlib.util.module_from_spec(spec8)
    spec8.loader.exec_module(gb)
    d = lib.Data()
    fold = d.folds().fold
    n_plot = len(d.plots)
    Zq, xyq = d.probes()
    oth = oth_all[oth_all["bioregion_id"] != 20].reset_index(drop=True)
    Zo, xyo = d.W(oth[EMB].to_numpy(np.float32)), oth[["x", "y"]].to_numpy()
    sel, info = select_other(20, d.Zg, oth, Zo, adj, rng)
    st = -d.good["iav"].to_numpy()
    S = score_all(Zq, xyq, d.Zg, d.xy_g, d.Zb, d.xy_b, st, Zo, xyo, sel)
    # two-stage gate: Youden cut of the baseline on bio-20 national natural vs cropland (09b)
    ci = np.setdiff1d(np.flatnonzero(d.bad["cultivated_test"].to_numpy().astype(bool)), d.conv_probe)
    gi = rng.choice(len(d.Zg), min(4000, len(d.Zg)), replace=False)
    Zn, xyn = np.vstack([d.Zg[gi], d.Zb[ci]]), np.vstack([d.xy_g[gi], d.xy_b[ci]])
    Tn = dor(mk(topk(Zn, xyn, d.Zg, d.xy_g)), mk(topk(Zn, xyn, d.Zb, d.xy_b)))
    yn = np.r_[np.ones(len(gi), bool), np.zeros(len(ci), bool)]
    thr = gb.youden(Tn[np.isfinite(Tn)], yn[np.isfinite(Tn)])
    T = S["baseline"]
    for c in ["S"] + ["S+" + n for n in WITH_STAB]:
        if c in S:
            C = S[c]
            S["2stage:" + c] = np.where(T >= thr, 10.0 + np.where(np.isfinite(C), C, T), T)
    res = {}
    for name, v in S.items():
        m = metrics(d.cls, v[:n_plot], v[n_plot:])
        m["bacc3"] = lib.ordinal_bacc(d.cls, v[:n_plot], fold, xy=d.xy_p)
        res[name] = {k: round(float(m[k]), 4) for k in ("auc_is", "auc_im", "auc_ms", "rho3", "bacc3",
                                                        "auc_int_vs_conv", "auc_sev_vs_conv")}
    return res, info


# --------------------------------------------------------------------------- national
def region(name, target, df, oth_all, adj, rng):
    t0 = time.time()
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < MIN_LAB or crop.sum() < MIN_LAB or aband.sum() < MIN_ABAND:
        return None, None
    W = fit_whitener(df.loc[good | aband, EMB].to_numpy(np.float32), seed=lib.SEED)
    Z, xy = W(df[EMB].to_numpy(np.float32)), df[["x", "y"]].to_numpy()
    oth = oth_all[oth_all["bioregion_id"] != target].reset_index(drop=True)
    Zo, xyo = W(oth[EMB].to_numpy(np.float32)), oth[["x", "y"]].to_numpy()
    sel, info = select_other(target, Z[good], oth, Zo, adj, rng)
    lab = np.flatnonzero(good | crop)
    fr = knndm_folds(xy[lab], xy[aband], seed=lib.SEED)
    tw = knndm.twcv_weights(xy[lab], xy[aband], fr.fold)
    fold = np.full(len(df), -1)
    fold[lab] = fr.fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw.weights
    probe = crop.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= PROBE_CAP else rng.choice(gi, PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    st_all = -df["iav"].to_numpy()
    scores, thr_tr = {}, {}
    for f in range(fr.k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        G = np.flatnonzero(good & (fold != f))
        B = np.flatnonzero((crop & (fold != f)) | built)
        out = score_all(Z[q], xy[q], Z[G], xy[G], Z[B], xy[B], st_all[G], Zo, xyo, sel)
        for r, v in out.items():
            scores.setdefault(r, np.full(len(df), np.nan))[q] = v
    # two-stage: Youden cut fitted on the other folds' out-of-fold baseline scores
    T = scores["baseline"]
    for c in ["S"] + ["S+" + n for n in WITH_STAB]:
        if c not in scores:
            continue
        O = np.full(len(df), np.nan)
        for f in range(fr.k):
            te = probe & (fold == f)
            tr = probe & (fold >= 0) & (fold != f) & np.isfinite(T)
            if not te.any():
                continue
            thr = lib_youden(T[tr], good[tr])
            Cf = np.where(np.isfinite(scores[c][te]), scores[c][te], T[te])
            O[te] = np.where(T[te] >= thr, 10.0 + Cf, T[te])
        scores["2stage:" + c] = O
    m = probe & (fold >= 0)
    y = good[m]
    rows = []
    base = wauc(y, T[m], wt[m])
    for r, v in scores.items():
        a = wauc(y, v[m], wt[m])
        rows.append({"region": name, "rule": r, "auc_twcv": a, "d_auc_twcv": a - base,
                     "n_natural": int(y.sum()), "n_crop": int((~y).sum()),
                     "n_other": int(len(sel[r.split("+")[-1]])) if r.split("+")[-1] in sel else 0})
    best = max((x for x in rows if x["rule"] in SPECS), key=lambda x: x["auc_twcv"])
    print(f"{name:>18}: nat {int(y.sum()):5d} crop {int((~y).sum()):5d}  base {base:.3f}  "
          f"best other {best['rule']} {best['auc_twcv']:.3f}  ({time.time() - t0:.0f}s)", flush=True)
    return rows, info


def wauc(y, s, w):
    from sklearn.metrics import roc_auc_score
    ok = np.isfinite(s)
    if y[ok].sum() < 5 or (~y[ok]).sum() < 5:
        return np.nan
    return float(roc_auc_score(y[ok], s[ok], sample_weight=w[ok]))


def lib_youden(s, y):
    o = np.argsort(s)
    s, y = s[o], y[o]
    j = (y.sum() - np.cumsum(y)) / y.sum() + np.cumsum(~y) / (~y).sum()
    i = int(np.argmax(j))
    return float((s[i] + s[min(i + 1, len(s) - 1)]) / 2)


def main():
    t0 = time.time()
    rng = np.random.default_rng(lib.SEED)
    R, D, ids, tf = core_grid()
    adj = adjacency(R, ids)
    print(f"core grid {R.shape}, {len(ids)} bioregions ({time.time() - t0:.0f}s)", flush=True)
    N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    N["core_km"] = core_km(N, R, D, ids, tf)
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    print("other-bioregion natural points by core depth: "
          + ", ".join(f">={d} km {int((oth_all['core_km'] >= d).sum())}" for d in (0, 5, 10, 20, 40)), flush=True)

    res_t, info_t = thicket(oth_all, adj, rng)
    (OUT / "other_cores_thicket.json").write_text(json.dumps({"scores": res_t, "selection": info_t}, indent=1))
    with pd.option_context("display.width", 250):
        print(pd.DataFrame(res_t).T.to_string(), flush=True)

    rows, infos = [], {}
    for b, df in N.groupby("bioregion_id"):
        r, info = region(str(int(b)), int(b), df.reset_index(drop=True), oth_all, adj, rng)
        if r:
            rows += r
            infos[str(int(b))] = info
    Tb = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    Tb = Tb[(Tb["set"] == "national") & (Tb["bioregion_id"] == 20)].reset_index(drop=True)
    r, info = region("20-thicket-blocks", 20, Tb, oth_all, adj, rng)
    if r:
        rows += r
        infos["20-thicket-blocks"] = info
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "other_cores_bioregions.parquet", index=False)
    summ = []
    for ru, g in res[res["rule"] != "baseline"].groupby("rule"):
        x = g["d_auc_twcv"].dropna()
        summ.append({"rule": ru, "n": len(x), "median_diff": round(float(x.median()), 4),
                     "mean_diff": round(float(x.mean()), 4), "n_better": int((x > 0.0005).sum()),
                     "n_worse": int((x < -0.0005).sum()), "worst": round(float(x.min()), 4),
                     "p": float(wilcoxon(x).pvalue) if (x != 0).any() else 1.0})
    summ = pd.DataFrame(summ).sort_values("median_diff", ascending=False)
    (OUT / "other_cores_national.json").write_text(json.dumps({"summary": summ.to_dict("records"),
                                                               "selection": infos}, indent=1))
    with pd.option_context("display.width", 250, "display.max_rows", 100):
        print(summ.to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
