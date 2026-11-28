"""Width of the per-point DoR 95% interval vs k (user, 2026-11-11).

Interval as deployed (41_v8_local): every reference pool (stable, converted, adjacent-bioregion, NIAPS) is
resampled with replacement (B = 200 draws); the point's DoR is recomputed per draw; interval =
[dor + q2.5(boot - dor), dor + q97.5(boot - dor)]; half-width = (q97.5 - q2.5) / 2. Bioregion scope, 2022,
full-data pools (nested_eval_fast.build), 3 km exclusion, mean of the terms. Query points: up to 300 old-field
sample points per bioregion. Settings: the nested_inv pick with k varied, plus the deployed config (nested_final).
Signal: the inter-quartile range of the old fields' DoR in the same bioregion (half-width / IQR).
Output: runs/nested_inv/dor_halfwidth_k.json. Run: pixi run --as-is python v8/bo/dor_halfwidth_k.py
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
import stage1_eval as s1  # noqa: E402
from stage1_eval import lib  # noqa: E402

B, L, NQ, EXCL = 200, 400, 300, 3000.0
KS = (5, 8, 11, 14, 17, 25, 35, 50)
pick = json.loads((HERE / "runs" / "nested_inv" / "final_pick.json").read_text())["snapped"]
P0 = {k: pick[k] for k in ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")} | {"thr": False, "no_inv_ref": True}
DEP = {"k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25, "thr": False}


def cand(Zq, xq, Zr, xr):
    """Sorted distances and pool indices of each query's L nearest references beyond EXCL."""
    S = Zq @ Zr.T
    ex = cKDTree(xq).sparse_distance_matrix(cKDTree(xr), EXCL, output_type="ndarray")
    if len(ex):
        S[ex["i"], ex["j"]] = -2.0
    l = min(L, S.shape[1])
    I = np.argpartition(-S, l - 1, axis=1)[:, :l]
    D = 1.0 - np.take_along_axis(S, I, 1)
    o = np.argsort(D, 1)
    return np.take_along_axis(D, o, 1), np.take_along_axis(I, o, 1)


def topk(D, I, k, mult=None):
    """Mean of the k smallest distances; mult (B, n_pool) = bootstrap multiplicities -> (B, nq)."""
    if mult is None:
        return D[:, :k].mean(1)
    M = mult[:, I]                                    # (B, nq, L)
    prev = np.cumsum(M, 2) - M
    take = np.clip(k - prev, 0, None)
    take = np.minimum(M, take)
    s = (take * D[None]).sum(2)
    n = take.sum(2)
    return np.where(n >= k, s / k, np.nan)


def scores(C, b, P, ks, rng):
    m = nf.build(C, 2022, b, P, C.R[b].full_stats, strict=True)
    if m is None:
        return None
    Y = C.Y[2022]
    r = np.flatnonzero(Y.bid == b)
    q = np.flatnonzero(Y.role[r] == "unlabelled")
    if len(q) > NQ:
        q = np.sort(np.random.default_rng([lib.SEED, b, 11]).choice(q, NQ, replace=False))
    Zq, xq = nf.wrows(m["Xu"][q], m["w"]), m["xy"][q]
    C_ = {t: cand(Zq, xq, *v) for t, v in m["pools"].items()}
    mult = {t: rng.poisson(1.0, (B, len(v[0]))).astype(np.int32) for t, v in m["pools"].items()}  # Poisson ≈ multinomial
    out = {}
    for k in ks:
        pt = {t: topk(*C_[t], k) for t in C_}
        bt = {t: topk(*C_[t], k, mult[t]) for t in C_}
        bad = [t for t in ("conv", "adj", "niaps") if t in C_]
        d0 = s1.combine([s1.dor(pt["good"], pt[t]) for t in bad], P["agg_t"])
        db = np.stack([s1.combine([s1.dor(bt["good"][i], bt[t][i]) for t in bad], P["agg_t"]) for i in range(B)])
        lo, hi = np.nanquantile(db - d0, [0.025, 0.975], axis=0)
        out[k] = {"half": (hi - lo) / 2, "dor": d0}
    return out


C = nf.Ctx()
res = {str(k): [] for k in KS} | {"deployed_k17_old4": []}
for b in s1.REGIONS:
    if not C.R[b].ok:
        continue
    rng = np.random.default_rng([lib.SEED, b, 12])
    s = scores(C, b, P0, KS, rng)
    d = scores(C, b, DEP, (17,), np.random.default_rng([lib.SEED, b, 12]))
    if s is None:
        continue
    for k in KS:
        h, x = s[k]["half"], s[k]["dor"]
        iqr = np.subtract(*np.nanpercentile(x, [75, 25]))
        res[str(k)].append({"b": b, "med_half": float(np.nanmedian(h)), "p90_half": float(np.nanpercentile(h, 90)),
                            "iqr": float(iqr), "ratio": float(np.nanmedian(h) / iqr)})
    if d is not None:
        h, x = d[17]["half"], d[17]["dor"]
        res["deployed_k17_old4"].append({"b": b, "med_half": float(np.nanmedian(h)), "p90_half": float(np.nanpercentile(h, 90)),
                                         "iqr": float(np.subtract(*np.nanpercentile(x, [75, 25]))),
                                         "ratio": float(np.nanmedian(h) / np.subtract(*np.nanpercentile(x, [75, 25])))})
    print(b, " ".join(f"k{k}:{res[str(k)][-1]['med_half']:.4f}" for k in KS), flush=True)
summ = {}
for key, rows in res.items():
    summ[key] = {c: float(np.median([r[c] for r in rows])) for c in ("med_half", "p90_half", "iqr", "ratio")} | {"n": len(rows)}
    print(key, {c: round(v, 4) for c, v in summ[key].items()})
(HERE / "runs" / "nested_inv" / "dor_halfwidth_k.json").write_text(json.dumps({"summary": summ, "rows": res}, indent=1))
