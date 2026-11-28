"""Geographic instead of embedding neighbours, out of fold in every bioregion (user, 2026-11-10).

Suggestion tested: choose the k neighbours of the reference and converted pools by ground distance (the k
nearest points beyond the probe's 3 km exclusion) instead of by embedding similarity; m = mean cosine distance
to those points. Variants (reference and converted pools; the adjacent and invaded pools keep the embedding
k-NN of the bioregion score unless the name ends in _all):
  emb            the bioregion-scope DoR with the deployed settings (k 17)
  geo<k>         k ground-nearest, k in GEO_K
  geo<k>_all     the same for all four pools
  geo<n>emb      the n ground-nearest, then the 17 most similar among them (n in GEO_N)
Deployed bioregion settings; out-of-fold design and weights exactly as nested_eval_fast.region ("emb" is checked
against it); plots (M) with the full-data bioregion-20 model of each year. No selection is made, so these are
descriptive CV values of fixed rules. Also the median km to the reference points used.
Output: runs/geo_eval.json. Run: pixi run --as-is python v8/bo/geo_eval.py
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
from nested_eval_fast import Pool, knn_many, whitener, wrows  # noqa: E402
from stage1_eval import lib, combine, dor, auc  # noqa: E402
import stage1_eval as s1  # noqa: E402

P = {**s1.DEPLOYED, "k": 17, "shrink": 0.075, "cut": 0.05, "old_km": 4.0, "agg_t": 1.0, "adj_km": 1.25, "excl_km": 3.0}
EXCL = 3000.0
GEO_K = (10, 17, 25, 50, 100)
GEO_N = (50, 100, 250, 1000)
VARIANTS = ["emb"] + [f"geo{k}" for k in GEO_K] + [f"geo{k}_all" for k in (17,)] + [f"geo{n}emb" for n in GEO_N]
NMAX = max(max(GEO_K), max(GEO_N))
CH = 256


def geo_means(pool, Zq, xq, kq_list, n_list, k_emb):
    """{("k", k): mean cos-dist to the k ground-nearest beyond EXCL; ("n", n): to the k_emb most similar among
    the n ground-nearest}, plus median km of the 17 ground-nearest (for the distance summary)."""
    nq = len(Zq)
    out = {("k", k): np.full(nq, np.nan, np.float32) for k in kq_list}
    out.update({("n", n): np.full(nq, np.nan, np.float32) for n in n_list})
    km = np.full(nq, np.nan)
    if pool is None or pool.n == 0 or nq == 0:
        return out, km
    Zr = np.ascontiguousarray(pool.ZrT.T)
    cnt = pool.tr.query_ball_point(xq, EXCL, return_length=True)
    for s in range(0, nq, CH):
        e = min(nq, s + CH)
        c = cnt[s:e]
        kq = int(min(pool.n, NMAX + c.max()))
        dd, ii = pool.tr.query(xq[s:e], kq)
        dd, ii = dd.reshape(e - s, -1), ii.reshape(e - s, -1)
        avail = kq - c                                      # points beyond EXCL among the kq queried
        pos = c[:, None] + np.arange(NMAX)[None, :]
        ok = pos < kq
        pos = np.minimum(pos, kq - 1)
        idx = np.take_along_axis(ii, pos, 1)
        dist = np.take_along_axis(dd, pos, 1)
        S = np.einsum("qd,qnd->qn", Zq[s:e], Zr[np.where(ok, idx, 0)])
        S[~ok] = np.nan
        D = 1.0 - S
        for k in kq_list:
            v = D[:, :k].mean(1)
            v[avail < k] = np.nan
            out[("k", k)][s:e] = v
        for n in n_list:
            Dn = np.where(np.isnan(D[:, :n]), np.inf, D[:, :n])
            top = np.sort(Dn, 1)[:, :k_emb]
            v = top.mean(1)
            v[(avail < n) & (avail < k_emb)] = np.nan
            v[~np.isfinite(v)] = np.nan
            out[("n", n)][s:e] = v
        km[s:e] = np.where(avail >= 17, np.median(dist[:, :17], 1) / 1000.0, np.nan)
    return out, km


def variant_scores(pools, Zq, xq, k):
    rb = knn_many(pools, Zq, xq, k, (EXCL,))
    fixed = [n for n in ("A", "I") if n in pools]
    sc = {"emb": combine([dor(rb[("G", EXCL)], rb[(n, EXCL)]) for n in ("B", "A", "I") if n in pools], P["agg_t"])}
    g, kmG = geo_means(pools["G"], Zq, xq, GEO_K, GEO_N, k)
    b, _ = geo_means(pools["B"], Zq, xq, GEO_K, GEO_N, k)
    for kk in GEO_K:
        mg = g[("k", kk)]
        sc[f"geo{kk}"] = combine([dor(mg, b[("k", kk)])] + [dor(mg, rb[(n, EXCL)]) for n in fixed], P["agg_t"])
    extra = {n: geo_means(pools[n], Zq, xq, (17,), (), k)[0][("k", 17)] for n in fixed}
    mg = g[("k", 17)]
    sc["geo17_all"] = combine([dor(mg, b[("k", 17)])] + [dor(mg, extra[n]) for n in fixed], P["agg_t"])
    for n in GEO_N:
        mg = g[("n", n)]
        sc[f"geo{n}emb"] = combine([dor(mg, b[("n", n)])] + [dor(mg, rb[(t, EXCL)]) for t in fixed], P["agg_t"])
    return sc, kmG


def region_geo(C, R):
    Y = C.Y[2022]
    k = int(P["k"])
    far = s1.far_rule(R.d_old, P["old_km"])
    fold, xy, iav = R.fold, R.xy, R.iav
    acc = {v: {g: [] for g in ("nat", "crop", "built", "inv")} for v in VARIANTS}
    W = {g: [] for g in ("nat", "crop", "built", "inv")}
    kms = []
    for f in range(R.fr_k):
        w = whitener(R.stats[f], float(P["shrink"]))
        Z = wrows(R.Xu, w)
        ia = Y.adj_select(R.b, R.oth, P["adj_km"], np.random.default_rng([lib.SEED, R.b, f, 2]))
        ia_pool = np.setdiff1d(ia, R.ia_probe[f])
        G = np.flatnonzero(R.good & (fold != f))
        st = G[(iav[G] <= np.nanquantile(iav[R.crop & (fold != f)], P["cut"])) & far[G]]
        if len(st) < max(s1.MIN_STABLE, k):
            continue
        Bi = np.flatnonzero((R.crop | R.built) & (fold != f))
        cn = np.flatnonzero(R.core & (fold != f))
        pools = {"G": Pool(Z[st], xy[st]), "B": Pool(Z[Bi], xy[Bi])}
        if len(ia_pool) >= k:
            pools["A"] = Pool(wrows(Y.Xu[R.oth[ia_pool]], w), R.xyo[ia_pool])
        if R.use_inv and len(cn) >= k:
            pools["I"] = Pool(Z[cn], xy[cn])
        for g, m in (("nat", R.nat_probe), ("crop", R.crop), ("built", R.built), ("inv", R.core if R.use_inv else None)):
            if m is None:
                continue
            q = np.flatnonzero(m & (fold == f))
            if not len(q):
                continue
            sc, km = variant_scores(pools, np.ascontiguousarray(Z[q], np.float32), xy[q], k)
            for v in VARIANTS:
                acc[v][g].append(sc[v])
            W[g].append(R.wt[q])
            if g == "nat":
                kms.append(km)
    cat = lambda v: np.concatenate(v) if v else np.array([])  # noqa: E731
    Wc = {g: cat(v) for g, v in W.items()}
    out = {}
    for v in VARIANTS:
        s = {g: cat(acc[v][g]) for g in acc[v]}
        a_crop = auc(s["nat"], s["crop"], Wc["nat"], Wc["crop"])
        a_built = auc(s["nat"], s["built"], Wc["nat"], Wc["built"]) if np.isfinite(s["built"]).sum() >= s1.MIN_BUILT else np.nan
        out[v] = {"auc_tr": float(np.nanmean([a_crop, a_built])) if np.isfinite([a_crop, a_built]).any() else None,
                  "auc_inv_w": auc(s["nat"], s["inv"], Wc["nat"], Wc["inv"]) if R.use_inv else None,
                  "nat_scored": float(np.isfinite(s["nat"]).mean())}
    k_ = cat(kms)
    return {"bioregion": int(R.b), "use_inv": bool(R.use_inv), "variants": out,
            "geo17_median_km_good": float(np.nanmedian(k_)) if np.isfinite(k_).any() else None}


def plots_geo(C):
    k = int(P["k"])
    res = {v: [] for v in VARIANTS}
    for y in (2022, 2025):
        m = nf.build(C, y, 20, P, C.full20[y], strict=False)
        ren = {"good": "G", "conv": "B", "adj": "A", "niaps": "I"}
        pools = {ren[n]: Pool(*v) for n, v in m["pools"].items()}
        q = C.plots[y]
        sc, _ = variant_scores(pools, np.ascontiguousarray(wrows(q["Xu"], m["w"]), np.float32), q["xy"], k)
        for v in VARIANTS:
            s = sc[v]
            for i, pr in enumerate(C.ns["plot_pairs"]):
                msk = np.isin(q["pf"], pr)
                cls, efg, ss, ww = q["cls"][msk], q["efg"][msk], s[msk], q["w"][msk]
                vw = [auc(ss[(efg == t) & (cls == a)], ss[(efg == t) & (cls == bb)], ww[(efg == t) & (cls == a)],
                          ww[(efg == t) & (cls == bb)]) for t in s1.TYPES for a, bb in s1.PAIRS]
                res[v].append(float(np.nanmean(vw)))
    return {v: float(np.mean(x)) for v, x in res.items()}


def main():
    C = nf.Ctx()
    rows = []
    for b in s1.REGIONS:
        if C.R[b].ok:
            rows.append(region_geo(C, C.R[b]))
            print(b, {v: round(rows[-1]["variants"][v]["auc_tr"] or np.nan, 3) for v in ("emb", "geo17", "geo250emb")}, flush=True)
    ref = {r["bioregion"]: r for r in nf.evaluate({k_: v for k_, v in P.items() if k_ != "excl_km"} | {"thr": False}, C)["regions"]}
    chk = max(abs(r["variants"]["emb"]["auc_tr"] - ref[r["bioregion"]]["auc_tr"]) for r in rows)
    M = plots_geo(C)
    summ = {}
    for v in VARIANTS:
        tr = [r["variants"][v]["auc_tr"] for r in rows if r["variants"][v]["auc_tr"] is not None]
        inv = [r["variants"][v]["auc_inv_w"] for r in rows if r["use_inv"] and r["variants"][v]["auc_inv_w"] is not None]
        dtr = [r["variants"][v]["auc_tr"] - r["variants"]["emb"]["auc_tr"] for r in rows
               if r["variants"][v]["auc_tr"] is not None and r["variants"]["emb"]["auc_tr"] is not None]
        dinv = [r["variants"][v]["auc_inv_w"] - r["variants"]["emb"]["auc_inv_w"] for r in rows
                if r["use_inv"] and r["variants"][v]["auc_inv_w"] is not None and r["variants"]["emb"]["auc_inv_w"] is not None]
        summ[v] = {"M": M[v], "auc_tr": float(np.median(tr)), "auc_inv": float(np.median(inv)),
                   "paired_tr_median": float(np.median(dtr)), "paired_tr_share_pos": float(np.mean(np.array(dtr) > 0)),
                   "paired_inv_median": float(np.median(dinv)), "paired_inv_share_pos": float(np.mean(np.array(dinv) > 0)),
                   "nat_scored_min": min(r["variants"][v]["nat_scored"] for r in rows)}
        print(v, {k_: round(x, 3) for k_, x in summ[v].items()}, flush=True)
    out = {"params": P, "check_emb_vs_nested_eval_fast_max_abs": chk, "summary": summ, "regions": rows,
           "geo17_median_km_good": float(np.median([r["geo17_median_km_good"] for r in rows if r["geo17_median_km_good"]]))}
    (HERE / "runs" / "geo_eval.json").write_text(json.dumps(out, indent=1, default=float))
    print("check emb vs nested_eval_fast auc_tr max abs diff", chk)


if __name__ == "__main__":
    main()
