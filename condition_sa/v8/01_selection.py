"""v8 experiment 1: label-free selection of intact references x scorer x scope.

For every (good-pool strategy, bad-pool strategy, scope, scorer) the 2,353 RF
training plots are scored against national reference points only (no plot
labels), with a 3 km exclusion around each probe applied to every fitted
component, and the scores are judged against the plots' intact / moderate /
severe labels. A sample of 1,500 national cropland points is scored the same
way, so "still separates natural from converted land" is checked throughout.

Label-using references are run alongside as the ceiling, out of fold
(geographic knndm folds matched to the national domain, plus a 3 km buffer:
no plot within 3 km of a held-out plot is used to fit for that fold):
  oracle      good = intact plots, bad = severe plots of the other folds,
              per EFG (as SBAPP) and pooled (to match the hybrid)
  rf          300-tree random forest on all three classes, per EFG, p(intact)
  hybrid      a forest (intact vs severe, other folds) picks which NATIONAL
              natural points are intact-like / severe-like; those are the pools

Threshold-free metrics only here (AUC, Spearman, Cohen's d); the 3-class
balanced accuracy of label-free scores is out of fold (cut points from the other
folds' plots); for label-using scores it needs nested folds -> 04_mapping.py.

Output: v8/results/selection_<emb>.parquet (one row per config) and
        v8/results/scores_<emb>.parquet (per-probe scores).
Run:    pixi run python v8/01_selection.py [--emb 2022|mean]
"""
from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import RandomForestClassifier

import lib
from lib import (EXCL_M, K, LOCAL_MAX_M, LOCAL_N, MIN_GAP, axis_fit, axis_global,
                 knn_global, metrics, ordinal_bacc)

OUT = lib.HERE / "results"
RF_KW = dict(n_estimators=300, max_features="sqrt", max_samples=0.632, random_state=123, n_jobs=-1)


# --------------------------------------------------------------- selection scores
def local_rank(v: np.ndarray, nb: list, min_n: int = 20) -> np.ndarray:
    """Share of the natural points within the neighbourhood with a lower value."""
    out = np.full(len(v), np.nan)
    for i, ix in enumerate(nb):
        w = v[ix]
        w = w[np.isfinite(w)]
        if len(w) >= min_n and np.isfinite(v[i]):
            out[i] = (w < v[i]).mean()
    return out


def selection_scores(d: lib.Data) -> dict[str, np.ndarray]:
    """Label-free 'how intact does this natural point look' scores, higher = more."""
    t = time.time()
    s = {}
    exb = d.tb.query_ball_point(d.xy_g, EXCL_M)
    m_bad = knn_global(d.Zg, d.Zb, exb)
    s["mbad"] = m_bad                                     # far from converted land
    w, *_ = axis_fit(d.Zg, d.Zb)
    s["axis"] = d.Zg @ w                                  # along natural-vs-converted line
    cur = s["axis"].copy()                                # self-training, 3 rounds
    for _ in range(3):
        top = cur >= np.quantile(cur, 0.75)
        w, *_ = axis_fit(d.Zg[top], d.Zb)
        cur = d.Zg @ w
    s["iter"] = cur
    exg = d.tg.query_ball_point(d.xy_g, 1_000.0)          # density, not spatial clumping
    s["dense"] = -knn_global(d.Zg, d.Zg, exg)
    s["stable"] = -d.good["iav"].to_numpy()               # low inter-annual variability
    for c, name in (("iav_detr", "stable_detr"), ("d1922", "drought"), ("maxjump", "nojump")):
        if c in d.good:
            s[name] = -d.good[c].to_numpy()
    s["remote"] = d.good["d_conv_m"].to_numpy()
    if "niaps_frac3" in d.good:
        s["noniaps"] = -(d.good["niaps_frac3"].to_numpy())
    # ranked among the natural points within 10 km: "most natural for here"
    nb = d.tg.query_ball_point(d.xy_g, 10_000.0)
    s["mbad_lr"] = local_rank(m_bad, nb)
    s["stable_lr"] = local_rank(s["stable"], nb)
    if "drought" in s:
        s["drought_lr"] = local_rank(s["drought"], nb)
    print(f"selection scores in {time.time() - t:.0f}s")
    return s


def good_strategies(d: lib.Data, s: dict) -> dict[str, np.ndarray]:
    n = len(d.Zg)
    top = lambda v, q: np.flatnonzero(v >= np.nanquantile(v, 1 - q))     # noqa: E731
    G = {"all": np.arange(n)}
    for q in (0.5, 0.25, 0.1):
        G[f"mbad_top{int(q * 100)}"] = top(s["mbad"], q)
        G[f"axis_top{int(q * 100)}"] = top(s["axis"], q)
        G[f"mbadlr_top{int(q * 100)}"] = top(s["mbad_lr"], q)
    for q in (0.75, 0.5, 0.25, 0.1):
        G[f"stable_top{int(q * 100)}"] = top(s["stable"], q)
    G["iter_top25"] = top(s["iter"], 0.25)
    G["dense_top50"] = top(s["dense"], 0.5)
    for km in (3, 6):
        G[f"remote_{km}km"] = np.flatnonzero(s["remote"] > km * 1000)
    if "noniaps" in s:
        G["no_niaps"] = np.flatnonzero(s["noniaps"] >= 0)
    for name in ("stable_lr", "stable_detr", "drought", "drought_lr", "nojump"):
        if name in s:
            G[f"{name}_top50"] = top(s[name], 0.5)
            G[f"{name}_top25"] = top(s[name], 0.25)
    G["stable50&mbadlr50"] = np.intersect1d(top(s["stable"], 0.5), top(s["mbad_lr"], 0.5))
    G["stablelr50&mbadlr50"] = np.intersect1d(top(s["stable_lr"], 0.5), top(s["mbad_lr"], 0.5))
    if "drought" in s:
        G["stable50&drought50"] = np.intersect1d(top(s["stable"], 0.5), top(s["drought"], 0.5))
    return G


def bad_strategies(d: lib.Data, s: dict) -> dict[str, np.ndarray | None]:
    """Indices into the NATURAL pool added to (or replacing) the converted pool."""
    low = lambda v, q: np.flatnonzero(v <= np.nanquantile(v, q))       # noqa: E731
    out = {"conv": None, "conv+low10": low(s["mbad"], 0.10), "low10": low(s["mbad"], 0.10)}
    out["conv+unstable10"] = low(s["stable"], 0.10)       # the most variable natural points
    return out


# --------------------------------------------------------------- scoring one config
def score_config(Zq, xyq, Gz, Gxy, Bz, Bxy, scope: str, lines=("axis", "lda")) -> dict[str, np.ndarray]:
    tg, tb = cKDTree(Gxy), cKDTree(Bxy)
    exb = tb.query_ball_point(xyq, EXCL_M)
    m_b = knn_global(Zq, Bz, exb)
    out = {"mbad": m_b}
    if scope == "global":
        exg = tg.query_ball_point(xyq, EXCL_M)
        m_g = knn_global(Zq, Gz, exg)
        out["dor"] = m_b / (m_g + m_b + lib.EPS)
        for kind in lines:
            out[kind] = axis_global(Zq, Gz, Bz, exg, exb, kind)
        return out
    # local: the LOCAL_N nearest good refs 3-50 km away, bad pool global (3 km excluded)
    m_g = np.full(len(Zq), np.nan, np.float32)
    ax = {kind: np.full(len(Zq), np.nan, np.float32) for kind in lines}
    mask_b = np.ones(len(Bz), bool)
    for i in range(len(Zq)):
        n_in = int(tg.query_ball_point(xyq[i], EXCL_M, return_length=True))
        kk = min(len(Gz), n_in + LOCAL_N)
        dd, jj = tg.query(xyq[i], k=kk, distance_upper_bound=LOCAL_MAX_M)
        dd, jj = np.atleast_1d(dd), np.atleast_1d(jj)
        loc = jj[np.isfinite(dd) & (dd > EXCL_M)]
        if len(loc) < K:
            continue
        L = Gz[loc]
        sims = L @ Zq[i]
        m_g[i] = (1.0 - np.sort(sims)[-K:]).mean()
        mask_b[exb[i]] = False
        Bi = Bz[mask_b]
        mask_b[exb[i]] = True
        for kind in lines:
            w, a_g, a_b = axis_fit(L, Bi, kind)
            if w is not None:
                ax[kind][i] = (Zq[i] @ w - a_b) / (a_g - a_b)
    out["dor"] = m_b / (m_g + m_b + lib.EPS)
    out.update(ax)
    return out


def neigh_select_dor(Zq, xyq, d, sel_score, n_neigh=500, q=0.25, chunk=256):
    """Two-stage good end: the probe's `n_neigh` most similar natural points
    (3 km exclusion) -- its own vegetation type, condition unknown -- then only
    the top `q` of those by the label-free naturalness score; m_good is the
    mean distance to the K nearest of that subset. Bad end: converted land.
    Excluded or unscored candidates never enter; < K valid -> NaN."""
    exg = d.tg.query_ball_point(xyq, EXCL_M)
    exb = d.tb.query_ball_point(xyq, EXCL_M)
    m_b = knn_global(Zq, d.Zb, exb)
    m_g = np.full(len(Zq), np.nan, np.float32)
    ZgT = np.ascontiguousarray(d.Zg.T)
    ss = np.asarray(sel_score, float)
    n_neigh = min(n_neigh, len(d.Zg) - 1)
    keep = max(K, int(round(n_neigh * q)))
    for a in range(0, len(Zq), chunk):
        S = Zq[a:a + chunk] @ ZgT
        for i, ex in enumerate(exg[a:a + chunk]):
            if ex:
                S[i, ex] = -2.0
        S[:, ~np.isfinite(ss)] = -2.0
        nn = np.argpartition(-S, n_neigh - 1, axis=1)[:, :n_neigh]
        for i in range(len(nn)):
            cand = nn[i][S[i, nn[i]] > -1.5]
            if len(cand) < K:
                continue
            top = cand[np.argsort(-ss[cand])[:keep]]
            if len(top) < K:
                continue
            m_g[a + i] = (1.0 - np.sort(S[i, top])[-K:]).mean()
    return {"dor": m_b / (m_g + m_b + lib.EPS)}


def summarise(rows, scores, name, d, n_plot, fold, s_all, meta, oof_bacc=True):
    for sc, v in s_all.items():
        v = np.asarray(v, float)
        r = metrics(d.cls, v[:n_plot], v[n_plot:])
        r["coverage"] = float(np.isfinite(v[:n_plot]).mean())
        r["bacc3"] = ordinal_bacc(d.cls, v[:n_plot], fold) if oof_bacc else np.nan
        r.update(meta, scorer=sc, config=f"{name}|{sc}")
        rows.append(r)
        scores[f"{name}|{sc}"] = v.astype(np.float32)


def buffered_fit(d, fold, f, buf=EXCL_M):
    """Plots usable to fit for held-out fold f: other folds, > buf from fold f."""
    fit = fold != f
    tq = cKDTree(d.xy_p[fold == f])
    dist, _ = tq.query(d.xy_p)
    return fit & (dist > buf)


def label_ceiling(d, fold, Zq, n_plot, k_folds, rows, scores):
    cls, efg = d.cls, d.efg
    nq = len(Zq)
    keys = ["oracle_efg|dor", "oracle_efg|axis", "oracle_efg|lda",
            "oracle_pooled|dor", "oracle_pooled|axis", "oracle_pooled|lda",
            "rf_efg|p_intact", "hybrid|dor", "hybrid|axis", "hybrid|lda"]
    out = {k: np.full(nq, np.nan, np.float32) for k in keys}
    conv = np.r_[np.zeros(n_plot, bool), np.ones(nq - n_plot, bool)]
    n_efg = len(np.unique(efg))

    def put(key, idx, v, avg):
        if avg:   # converted probes: average over the EFG models
            out[key][idx] = np.nan_to_num(out[key][idx]) + v / n_efg
        else:
            out[key][idx] = v

    def oracle(prefix, idx, Gi, Bi, avg):
        Z = Zq[idx]
        none = [[]] * len(Z)
        mg, mb = knn_global(Z, Gi, none), knn_global(Z, Bi, none)
        put(f"{prefix}|dor", idx, mb / (mg + mb + lib.EPS), avg)
        put(f"{prefix}|axis", idx, axis_global(Z, Gi, Bi, none, none, "axis"), avg)
        put(f"{prefix}|lda", idx, axis_global(Z, Gi, Bi, none, none, "lda"), avg)

    for f in list(range(k_folds)) + ["all"]:
        if f == "all":
            q, fit = conv, np.ones(n_plot, bool)
        else:
            q = np.r_[fold == f, np.zeros(nq - n_plot, bool)]
            fit = buffered_fit(d, fold, f)
        if not q.any():
            continue
        avg = f == "all"
        q_efg = np.r_[efg, np.array(["ALL"] * (nq - n_plot))][q]
        for e in np.unique(efg):
            sel = (q_efg == e) | (q_efg == "ALL")
            idx = np.flatnonzero(q)[sel]
            if len(idx) == 0:
                continue
            fe = fit & (efg == e)
            oracle("oracle_efg", idx, d.Zp[fe & (cls == "intact")], d.Zp[fe & (cls == "severe")], avg)
            r = RandomForestClassifier(**RF_KW).fit(d.Zp[fe], cls[fe])
            put("rf_efg|p_intact", idx, r.predict_proba(Zq[idx])[:, list(r.classes_).index("intact")], avg)
        idx = np.flatnonzero(q)
        oracle("oracle_pooled", idx, d.Zp[fit & (cls == "intact")], d.Zp[fit & (cls == "severe")], False)
        # hybrid: forest (intact vs severe) ranks national natural points
        sel = fit & np.isin(cls, ["intact", "severe"])
        r = RandomForestClassifier(**RF_KW).fit(d.Zp[sel], cls[sel] == "intact")
        pg = r.predict_proba(d.Zg)[:, 1]
        gi, lo = np.flatnonzero(pg >= 0.7), np.flatnonzero(pg <= 0.3)
        Bz, Bxy = np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]])
        sc = score_config(Zq[idx], np.vstack([d.xy_p, d.xy_b[d.conv_probe]])[idx],
                          d.Zg[gi], d.xy_g[gi], Bz, Bxy, "global")
        for k in ("dor", "axis", "lda"):
            out[f"hybrid|{k}"][idx] = sc[k]
        print(f"fold {f}: fit plots {int(fit.sum())}  hybrid nG={len(gi)} nB_nat={len(lo)}")

    groups = {}
    for k, v in out.items():
        g, sc = k.split("|")
        groups.setdefault(g, {})[sc] = v
    for g, arrs in groups.items():
        fam = g.split("_")[0]
        summarise(rows, scores, f"{g}|labels|-", d, n_plot, fold, arrs,
                  {"family": "label-using", "scope": g, "good": g, "bad": "-"}, oof_bacc=False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--emb", default="2022", choices=["2022", "mean"])
    ap.add_argument("--no-local", action="store_true")
    a = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    t0 = time.time()
    d = lib.Data(emb=a.emb)
    fr = d.folds()
    fold = fr.fold
    print(f"plots {len(d.plots)}  natural {len(d.Zg)}  converted {len(d.Zb)}  "
          f"knndm W={fr.W:.0f} q={fr.q} {fr.clustering}")
    Zq, xyq = d.probes()
    n_plot = len(d.plots)
    s = selection_scores(d)
    Gs, Bs = good_strategies(d, s), bad_strategies(d, s)
    rows, scores = [], {}
    B_EXTRA_G = ("all", "mbadlr_top25", "stable_top50", "stable50&mbadlr50")

    for scope in (("global",) if a.no_local else ("global", "local")):
        for bname, low in Bs.items():
            for gname, gi in Gs.items():
                if bname != "conv" and gname not in B_EXTRA_G:
                    continue
                t = time.time()
                gi_ = np.setdiff1d(gi, low) if low is not None else gi
                if bname == "conv":
                    Bz, Bxy = d.Zb, d.xy_b
                elif bname.startswith("conv+"):
                    Bz, Bxy = np.vstack([d.Zb, d.Zg[low]]), np.vstack([d.xy_b, d.xy_g[low]])
                else:
                    Bz, Bxy = d.Zg[low], d.xy_g[low]
                sc = score_config(Zq, xyq, d.Zg[gi_], d.xy_g[gi_], Bz, Bxy, scope)
                if gname != "all" or bname == "low10":
                    sc.pop("mbad")    # m_bad depends only on the bad pool: report it once
                name = f"{scope}|{gname}|{bname}"
                summarise(rows, scores, name, d, n_plot, fold, sc,
                          {"family": "label-free", "scope": scope, "good": gname, "bad": bname,
                           "n_good": len(gi_), "n_bad": len(Bz)})
                best = max(r["auc_is"] for r in rows[-len(sc):])
                print(f"{name:45s} nG={len(gi_):6d} best AUC i-s {best:.3f}  {time.time() - t:4.0f}s")

    for sname in ("mbad_lr", "stable"):
        for nn_, q_ in ((500, 0.25), (2000, 0.25)):
            t = time.time()
            sc = neigh_select_dor(Zq, xyq, d, s[sname], nn_, q_)
            name = f"neigh|neigh{nn_}_{sname}_top{int(q_ * 100)}|conv"
            summarise(rows, scores, name, d, n_plot, fold, sc,
                      {"family": "label-free", "scope": "neigh", "good": name.split("|")[1],
                       "bad": "conv", "n_good": int(nn_ * q_), "n_bad": len(d.Zb)})
            print(f"{name:45s} AUC i-s {rows[-1]['auc_is']:.3f}  {time.time() - t:4.0f}s")

    # the probe's own inter-annual behaviour as a score (no references at all)
    conv_rows = d.bad.iloc[d.conv_probe]
    tmp = {}
    for c in ("iav", "iav_detr", "d1922", "maxjump"):
        if c in d.plots:
            tmp[f"neg_{c}"] = -np.r_[d.plots[c].to_numpy(), conv_rows[c].to_numpy()]
    summarise(rows, scores, "temporal|own|-", d, n_plot, fold, tmp,
              {"family": "label-free", "scope": "own", "good": "-", "bad": "-"})

    label_ceiling(d, fold, Zq, n_plot, fr.k, rows, scores)

    res = pd.DataFrame(rows)
    res["emb"] = a.emb
    res.to_parquet(OUT / f"selection_{a.emb}.parquet", index=False)
    sc = pd.DataFrame(scores)
    sc["probe"] = np.r_[d.plots["pid"].to_numpy(), d.bad["pid"].to_numpy()[d.conv_probe]]
    sc["cls"] = np.r_[d.cls, np.array(["converted"] * len(d.conv_probe))]
    sc["efg"] = np.r_[d.efg, np.array(["-"] * len(d.conv_probe))]
    sc["fold"] = np.r_[fold, -np.ones(len(d.conv_probe), int)]
    sc["x"], sc["y"] = xyq[:, 0], xyq[:, 1]
    sc.to_parquet(OUT / f"scores_{a.emb}.parquet", index=False)
    sel = pd.DataFrame({k: v for k, v in s.items()})
    sel["pid"] = d.good["pid"].to_numpy()
    sel.to_parquet(OUT / f"selection_scores_{a.emb}.parquet", index=False)
    (OUT / f"folds_{a.emb}.json").write_text(json.dumps(fr.summary(), default=str, indent=1))
    cols = ["config", "n_good", "coverage", "auc_is", "auc_im", "auc_ms", "rho3", "d_is", "bacc3",
            "auc_int_vs_conv", "auc_sev_vs_conv"]
    with pd.option_context("display.width", 250, "display.max_rows", 500):
        print(res.sort_values("auc_is", ascending=False)[cols].round(3).to_string(index=False))
    print(f"done in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
