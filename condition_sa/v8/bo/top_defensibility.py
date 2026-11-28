"""Defensibility table for the top candidates (user, 11 Nov): top 10 distinct grid-snapped BO configs by full-data
invaded AUC (transformed AUC >= .91; runs/nested_inv/top_set.json), plus the pick with k = 17 and k = 35, and the
deployed config. Per candidate: full-data accuracy (nested_eval_fast.evaluate, as boot_rule_eval.py), coverage
(bioregions whose full-data model builds, i.e. stable pool >= max(25, k) etc.; sample points in them), DoR precision
(bootstrap interval as dor_halfwidth_k.py; half-width / IQR of old-field DoR) and the share of points whose interval
clears the bioregion's Youden threshold (stable vs converted, as 41_), for natural ('good') and old-field points.
Output: runs/nested_inv/top_defensibility.json. Run: pixi run --as-is python v8/bo/top_defensibility.py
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
PK = ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")
OUT = HERE / "runs" / "nested_inv"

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



def youden(s, y):
    ok = np.isfinite(s); s, y = s[ok], y[ok]
    if y.sum() < 10 or (~y).sum() < 10:
        return np.nan
    o = np.argsort(-s); tpr = np.cumsum(y[o]) / y.sum(); fpr = np.cumsum(~y[o]) / (~y).sum(); so = s[o]
    end = np.r_[so[1:] != so[:-1], True]
    return float(so[int(np.argmax(np.where(end, tpr - fpr, -np.inf)))])


def region(C, b, P):
    m = nf.build(C, 2022, b, P, C.R[b].full_stats, strict=True)
    if m is None:
        return None
    k = int(P["k"]); Y = C.Y[2022]
    r = np.flatnonzero(Y.bid == b); role = Y.role[r]
    Z = nf.wrows(m["Xu"], m["w"])
    def dor_of(idx, mult=None):
        Cd = {t: cand(Z[idx], m["xy"][idx], *v) for t, v in m["pools"].items()}
        bad = [t for t in ("conv", "adj", "niaps") if t in Cd]
        pt = {t: topk(*Cd[t], k) for t in Cd}
        d0 = s1.combine([s1.dor(pt["good"], pt[t]) for t in bad], P["agg_t"])
        if mult is None:
            return d0
        bt = {t: topk(*Cd[t], k, mult[t]) for t in Cd}
        db = np.stack([s1.combine([s1.dor(bt["good"][i], bt[t][i]) for t in bad], P["agg_t"]) for i in range(B)])
        lo, hi = np.nanquantile(db - d0, [0.025, 0.975], axis=0)
        return d0, d0 + lo, d0 + hi
    keep = np.flatnonzero(m["stable"] | m["bad"])
    thr = youden(dor_of(keep), m["stable"][keep])
    rng = np.random.default_rng([lib.SEED, b, 12])
    mult = {t: rng.poisson(1.0, (B, len(v[0]))).astype(np.int32) for t, v in m["pools"].items()}
    out = {"b": b, "n_pts": int(len(r)), "n_stable": m["n_st"], "adj": "adj" in m["pools"], "thr": thr}
    for name, sel in (("old", role == "unlabelled"), ("nat", role == "good")):
        q = np.flatnonzero(sel)
        if len(q) > NQ:
            q = np.sort(np.random.default_rng([lib.SEED, b, 11]).choice(q, NQ, replace=False))
        if not len(q):
            continue
        d0, lo, hi = dor_of(q, mult)
        h = (hi - lo) / 2
        out[name] = {"half": float(np.nanmedian(h)), "iqr": float(np.subtract(*np.nanpercentile(d0, [75, 25]))),
                     "decisive": float(np.mean((lo > thr) | (hi < thr))) if np.isfinite(thr) else None,
                     "good": float(np.mean(lo > thr)) if np.isfinite(thr) else None}
    return out


top = json.loads((OUT / "top_set.json").read_text())
cands, seen = [], []
for x in top:
    s = {k: x["snapped"][k] for k in PK}
    if s not in seen:
        seen.append(s); cands.append((f"top{len(cands) + 1}", s))
cands = cands[:10]
pick = cands[0][1]
cands += [("pick_k17", {**pick, "k": 17}), ("pick_k35", {**pick, "k": 35}),
          ("deployed", {"k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25})]
C = nf.Ctx()
res = []
base_inv = None
for name, p in cands:
    P = p | {"thr": False, "no_inv_ref": name != "deployed"}
    ev = nf.evaluate(P, C)
    R, pj = ev["regions"], ev["plots"]
    inv = {x["bioregion"]: x["auc_inv_w"] for x in R if x.get("auc_inv_w") is not None}
    if base_inv is None:
        base_inv = inv
    d = np.array([inv[b] - base_inv[b] for b in base_inv if b in inv])
    bm = np.median(d[np.random.default_rng(3).integers(0, len(d), (2000, len(d)))], 1)
    acc = {"M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)])),
           "inv": float(np.median(list(inv.values()))),
           "tr": float(np.median([x["auc_tr"] for x in R if x.get("auc_tr") is not None])),
           "inv_vs_pick": [float(np.median(d)), float(np.quantile(bm, .025)), float(np.quantile(bm, .975))]}
    regs = [g for b in s1.REGIONS if C.R[b].ok for g in [region(C, b, P)] if g is not None]
    tot = sum(int((C.Y[2022].bid == b).sum()) for b in s1.REGIONS if C.R[b].ok)
    med = lambda grp, c: float(np.nanmedian([g[grp][c] for g in regs if grp in g and g[grp][c] is not None]))  # noqa: E731
    sm = acc | {"n_regions": len(regs), "pt_share": sum(g["n_pts"] for g in regs) / tot,
                "min_stable": min(g["n_stable"] for g in regs), "n_adj": sum(g["adj"] for g in regs),
                "half_old": med("old", "half"), "ratio_old": float(np.nanmedian([g["old"]["half"] / g["old"]["iqr"] for g in regs if "old" in g])),
                "dec_old": med("old", "decisive"), "dec_nat": med("nat", "decisive"), "half_nat": med("nat", "half")}
    res.append({"name": name, "params": p, "summary": sm, "regions": regs})
    print(name, p, {a: (round(v, 3) if isinstance(v, float) else v) for a, v in sm.items()}, flush=True)
    (OUT / "top_defensibility.json").write_text(json.dumps(res, indent=1, default=float))
