"""v8 experiment 11: frozen methods on an untouched test set (review suggestion 7).

Every v8 rule was developed while looking at the 2,353 SBAPP RF training plots.
The independent test is the expert-consensus thicket points that are NOT
training plots: 640 intact / 493 moderate / 699 severe / 305 transformed
(plurality of 5 labellers, ties dropped; national/06_thicket_expert_compare.py).
No v8 script has read them.

Frozen list -- fixed on 2026-10-13 BEFORE the reference-only results of
10_reference_only.py were seen, and not changed after this file first ran:
  F1  DoR, all natural vs converted                    (current national method)
  F2  DoR, stable quarter vs converted + 10% most variable naturals (v8 best)
  F3  two-stage: gate F1 at the bio-20 natural-vs-cropland Youden cut, rank by F2
  F4  reference-only, all natural, pct_glob            (10_reference_only.py)
  F5  reference-only, stable quarter, pct_glob
  S1  supervised ceiling: RF (300 trees) on the training plots, p(intact) - p(severe)
  S2  label-using DoR: intact vs severe training plots
Label-free methods use no plot labels at all; S1/S2 are trained on the training
plots, dropping plots within 3 km of any test point of the same spatial fold
(10 k-means folds of the test points). Every reference pool drops points within
3 km of the probe. Whitening as in lib.Data (national natural + abandoned).

Metrics on the test points: Spearman with intact > moderate > severe (rho3),
AUC intact vs severe / intact vs moderate / moderate vs severe, AUC severe vs
transformed, and 3-class balanced accuracy with the two cut points fitted on
the TRAINING plots' scores (a genuine transfer; for S1 the RF arg-max class).
Intervals: 1,000 bootstrap draws of 5 km cells of test points; paired
differences against F1.
Output: v8/results/frozen_test.json, v8/data/test_points.parquet (cache)
Run:    pixi run python v8/11_frozen_test.py
"""
from __future__ import annotations

import glob
import importlib.util
import json
import time

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score

import lib
from lib import EMB, EXCL_M, ORD

D = lib.HERE.parent / "national" / "data" / "aef" / "thicket"
OUT = lib.HERE / "results"
CELL_M, N_BOOT = 5_000.0, 1000
TEST_ORD = {**ORD, "transformed": -1}


def _load(name, fn):
    spec = importlib.util.spec_from_file_location(name, lib.HERE / fn)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


sel = _load("sel", "01_selection.py")
gb = _load("gb", "08_good_vs_bad.py")
ro = _load("ro", "10_reference_only.py")


def test_points() -> pd.DataFrame:
    cache = lib.HERE / "data" / "test_points.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    e = pd.read_csv(D / "expert_points_scored.csv")
    e = e[e["consensus"].notna() & e["train_class"].isna()][["pid", "consensus", "efg"]]
    meta = pd.read_parquet(D / "meta.parquet")[["pid", "x", "y", "bioregion_id"]]
    e = e.merge(meta, on="pid", how="inner")
    want = list(e["pid"])
    fr = [pq.read_table(f, columns=["point_id", "year"] + EMB,
                        filters=[("point_id", "in", want), ("year", "=", 2022)]).to_pandas()
          for f in sorted(glob.glob(str(D / "2022_*.parquet")))]
    emb = pd.concat(fr, ignore_index=True).drop_duplicates("point_id")
    emb = emb[np.isfinite(emb[EMB].to_numpy(float)).all(1)]
    e = e.merge(emb.drop(columns="year").rename(columns={"point_id": "pid"}), on="pid", how="inner")
    e[EMB] = e[EMB].astype(np.float32)
    e.to_parquet(cache, index=False)
    return e


def metric_set(cls, s):
    o = np.array([TEST_ORD[c] for c in cls])
    ok = np.isfinite(s)
    nat = ok & (o >= 0)
    r = {"rho3": float(spearmanr(s[nat], o[nat]).statistic)}

    def auc(hi, lo):
        m = ok & np.isin(cls, [hi, lo])
        y = cls[m] == hi
        return float(roc_auc_score(y, s[m])) if y.sum() >= 10 and (~y).sum() >= 10 else np.nan
    r.update(auc_is=auc("intact", "severe"), auc_im=auc("intact", "moderate"),
             auc_ms=auc("moderate", "severe"), auc_st=auc("severe", "transformed"))
    return r


def bacc3(cls_te, s_te, cls_tr, s_tr, n_grid=60):
    o_tr = np.array([ORD[c] for c in cls_tr])
    ok = np.isfinite(s_tr)
    q = np.quantile(s_tr[ok], np.linspace(0.02, 0.98, n_grid))
    best, cut = -1, (q[0], q[-1])
    for i in range(len(q)):
        for hi in q[i + 1:]:
            p = np.where(s_tr[ok] < q[i], 0, np.where(s_tr[ok] < hi, 1, 2))
            ba = np.mean([np.mean(p[o_tr[ok] == c] == c) for c in (0, 1, 2)])
            if ba > best:
                best, cut = ba, (q[i], hi)
    m = np.isin(cls_te, list(ORD)) & np.isfinite(s_te)
    o = np.array([ORD[c] for c in cls_te[m]])
    p = np.where(s_te[m] < cut[0], 0, np.where(s_te[m] < cut[1], 1, 2))
    return float(np.mean([np.mean(p[o == c] == c) for c in (0, 1, 2)]))


def main():
    t0 = time.time()
    d = lib.Data()
    T = test_points()
    cls = T["consensus"].to_numpy()
    print("test points:", T["consensus"].value_counts().to_dict())
    Zt = d.W(T[EMB].to_numpy(np.float32))
    xyt = T[["x", "y"]].to_numpy()
    # probes: training plots (for cut points) then test points
    Zq, xyq = np.vstack([d.Zp, Zt]), np.vstack([d.xy_p, xyt])
    n_tr = len(d.Zp)

    st = -d.good["iav"].to_numpy()
    g25 = np.flatnonzero(st >= np.nanquantile(st, 0.75))
    u10 = np.flatnonzero(st <= np.nanquantile(st, 0.10))
    S = {}
    S["F1 DoR all vs conv"] = sel.score_config(Zq, xyq, d.Zg, d.xy_g, d.Zb, d.xy_b, "global", lines=())["dor"]
    g = np.setdiff1d(g25, u10)
    S["F2 DoR stable25 vs conv+unstable10"] = sel.score_config(
        Zq, xyq, d.Zg[g], d.xy_g[g], np.vstack([d.Zb, d.Zg[u10]]),
        np.vstack([d.xy_b, d.xy_g[u10]]), "global", lines=())["dor"]
    # F3 gate: exactly 09_two_stage_thicket.py
    rng = np.random.default_rng(lib.SEED)
    gi = rng.choice(len(d.Zg), min(4000, len(d.Zg)), replace=False)
    ci = np.setdiff1d(np.flatnonzero(d.bad["cultivated_test"].to_numpy().astype(bool)), d.conv_probe)
    Tn = sel.score_config(np.vstack([d.Zg[gi], d.Zb[ci]]), np.vstack([d.xy_g[gi], d.xy_b[ci]]),
                          d.Zg, d.xy_g, d.Zb, d.xy_b, "global", lines=())["dor"]
    yn = np.r_[np.ones(len(gi), bool), np.zeros(len(ci), bool)]
    thr = gb.youden(Tn[np.isfinite(Tn)], yn[np.isfinite(Tn)])
    F1, F2 = S["F1 DoR all vs conv"], S["F2 DoR stable25 vs conv+unstable10"]
    S["F3 two-stage"] = np.where(F1 >= thr, 10.0 + np.where(np.isfinite(F2), F2, F1), F1)
    S["F4 ref-only all pct"] = ro.ref_scores(Zq, xyq, d.Zg, d.xy_g)["pct_glob"]
    S["F5 ref-only stable25 pct"] = ro.ref_scores(Zq, xyq, d.Zg[g25], d.xy_g[g25])["pct_glob"]
    print(f"label-free scores in {time.time() - t0:.0f}s")

    # supervised, spatially buffered by test fold
    km = KMeans(10, n_init=10, random_state=lib.SEED).fit(xyt)
    tf = km.labels_
    s1 = np.full(len(T), np.nan)
    s2 = np.full(len(T), np.nan)
    rf_cls = np.full(len(T), -1)
    for f in range(10):
        te = tf == f
        dist, _ = cKDTree(xyt[te]).query(d.xy_p)
        tr = dist > EXCL_M
        rf = RandomForestClassifier(**sel.RF_KW).fit(d.Zp[tr], d.cls[tr])
        P = rf.predict_proba(Zt[te])
        c = list(rf.classes_)
        s1[te] = P[:, c.index("intact")] - P[:, c.index("severe")]
        rf_cls[te] = np.array([ORD[x] for x in np.array(c)[P.argmax(1)]])
        gi_ = np.flatnonzero(tr & (d.cls == "intact"))
        bi_ = np.flatnonzero(tr & (d.cls == "severe"))
        s2[te] = sel.score_config(Zt[te], xyt[te], d.Zp[gi_], d.xy_p[gi_], d.Zp[bi_], d.xy_p[bi_],
                                  "global", lines=())["dor"]
    print(f"supervised in {time.time() - t0:.0f}s")

    test = {k: v[n_tr:] for k, v in S.items()}
    test["S1 RF p(intact)-p(severe)"] = s1
    test["S2 DoR intact vs severe plots"] = s2

    cell = (np.floor(xyt[:, 0] / CELL_M).astype(np.int64) * 100_003
            + np.floor(xyt[:, 1] / CELL_M).astype(np.int64))
    cells, inv = np.unique(cell, return_inverse=True)
    members = [np.flatnonzero(inv == i) for i in range(len(cells))]
    brng = np.random.default_rng(lib.SEED)
    draws = [np.concatenate([members[j] for j in brng.integers(0, len(cells), len(cells))])
             for _ in range(N_BOOT)]

    res = {"n_test": T["consensus"].value_counts().to_dict(), "n_cells": int(len(cells)),
           "gate_threshold": thr, "methods": {}}
    base = test["F1 DoR all vs conv"]
    for k, v in test.items():
        r = metric_set(cls, v)
        if k.startswith("F"):
            r["bacc3"] = bacc3(cls, v, d.cls, S[k][:n_tr])
        elif k.startswith("S1"):
            m = np.isin(cls, list(ORD))
            o = np.array([ORD[c] for c in cls[m]])
            r["bacc3"] = float(np.mean([np.mean(rf_cls[m][o == c] == c) for c in (0, 1, 2)]))
        bs = np.array([[metric_set(cls[i], v[i])[m] for m in ("rho3", "auc_is")]
                       + [metric_set(cls[i], v[i])["rho3"] - metric_set(cls[i], base[i])["rho3"]]
                       for i in draws])
        r["rho3_ci"] = np.nanpercentile(bs[:, 0], [2.5, 97.5]).round(3).tolist()
        r["auc_is_ci"] = np.nanpercentile(bs[:, 1], [2.5, 97.5]).round(3).tolist()
        r["d_rho3_vs_F1_ci"] = np.nanpercentile(bs[:, 2], [2.5, 97.5]).round(3).tolist()
        res["methods"][k] = r
        print(f"{k:<36} " + " ".join(f"{m}={r[m]:.3f}" for m in
                                      ("rho3", "auc_is", "auc_im", "auc_ms", "auc_st", "bacc3") if m in r)
              + f"  rho3 CI {r['rho3_ci']}  d vs F1 {r['d_rho3_vs_F1_ci']}")
    # the same methods on the training plots, for the optimism gap
    tr_m = {}
    for k in S:
        v = S[k][:n_tr]
        tr_m[k] = {"rho3": float(spearmanr(v, [ORD[c] for c in d.cls], nan_policy="omit").statistic),
                   "auc_is": float(roc_auc_score(d.cls[np.isin(d.cls, ["intact", "severe"])] == "intact",
                                                 v[np.isin(d.cls, ["intact", "severe"])]))}
    res["training_plots_same_methods"] = tr_m
    print(json.dumps(tr_m, indent=1))
    (OUT / "frozen_test.json").write_text(json.dumps(res, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
