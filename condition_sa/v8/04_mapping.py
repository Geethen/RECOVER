"""v8 experiment 4: from ranking to a 3-class map, and an honest "best label-free".

(a) Nested 3-class balanced accuracy for label-using scores. For held-out fold
    f, the scores of fold f come from references / models fitted on the other
    folds (3 km buffer); the two cut points are fitted on CALIBRATION scores of
    the other folds, each of which is itself scored without f and without its
    own fold. So no label of fold f touches either the model or the cut points.
    The RF is also read by arg-max (its native 3-class map).
(b) Nested choice of the label-free configuration: for each fold, the config
    with the best Spearman (class order) on the other folds' plots is chosen,
    then scored on the fold. Reported as the mean of per-fold metrics, next to
    the fixed baseline and the fixed pre-declared candidates.
(c) Label-free combinations: percentile-average of a DoR score and the probe's
    own inter-annual stability (-iav), both label-free.

Output: v8/results/mapping.json
"""
from __future__ import annotations

import importlib.util
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import rankdata, spearmanr
from sklearn.ensemble import RandomForestClassifier

import lib
from lib import ORD, axis_global, knn_global, metrics

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
OUT = lib.HERE / "results"


def fit_cuts(s, o, n_grid=60):
    ok = np.isfinite(s)
    s, o = s[ok], o[ok]
    q = np.quantile(s, np.linspace(0.02, 0.98, n_grid))
    best, cut = -1, (q[0], q[-1])
    for i in range(len(q)):
        for hi in q[i + 1:]:
            p = np.where(s < q[i], 0, np.where(s < hi, 1, 2))
            ba = np.mean([np.mean(p[o == c] == c) for c in (0, 1, 2) if (o == c).any()])
            if ba > best:
                best, cut = ba, (q[i], hi)
    return cut


def bacc(pred, o):
    m = pred >= 0
    return float(np.mean([np.mean(pred[m & (o == c)] == c) for c in (0, 1, 2)]))


def per_class_recall(pred, o):
    return {c: float(np.mean(pred[o == i] == i)) for c, i in ORD.items()}


# ------------------------------------------------------------ label-using scorers
def make_scorers(d):
    cls, efg = d.cls, d.efg
    kw = sel.RF_KW

    def oracle(fit, q):
        out = {"oracle_efg|dor": np.full(q.sum(), np.nan), "oracle_efg|lda": np.full(q.sum(), np.nan),
               "oracle_efg|axis": np.full(q.sum(), np.nan)}
        qi = np.flatnonzero(q)
        for e in np.unique(efg[q]):
            m = efg[qi] == e
            Z = d.Zp[qi[m]]
            fe = fit & (efg == e)
            G, B = d.Zp[fe & (cls == "intact")], d.Zp[fe & (cls == "severe")]
            none = [[]] * len(Z)
            mg, mb = knn_global(Z, G, none), knn_global(Z, B, none)
            out["oracle_efg|dor"][m] = mb / (mg + mb + lib.EPS)
            out["oracle_efg|lda"][m] = axis_global(Z, G, B, none, none, "lda")
            out["oracle_efg|axis"][m] = axis_global(Z, G, B, none, none, "axis")
        return out

    def rf(fit, q):
        p = np.full(q.sum(), np.nan)
        arg = np.full(q.sum(), -1)
        qi = np.flatnonzero(q)
        for e in np.unique(efg[q]):
            m = efg[qi] == e
            fe = fit & (efg == e)
            r = RandomForestClassifier(**kw).fit(d.Zp[fe], cls[fe])
            P = r.predict_proba(d.Zp[qi[m]])
            p[m] = P[:, list(r.classes_).index("intact")]
            arg[m] = np.array([ORD[c] for c in r.classes_])[P.argmax(1)]
        return {"rf_efg|p_intact": p, "_rf_argmax": arg}

    def hybrid(fit, q):
        s2 = fit & np.isin(cls, ["intact", "severe"])
        r = RandomForestClassifier(**kw).fit(d.Zp[s2], cls[s2] == "intact")
        pg = r.predict_proba(d.Zg)[:, 1]
        gi, lo = np.flatnonzero(pg >= 0.7), np.flatnonzero(pg <= 0.3)
        Bz, Bxy = np.vstack([d.Zb, d.Zg[lo]]), np.vstack([d.xy_b, d.xy_g[lo]])
        sc = sel.score_config(d.Zp[q], d.xy_p[q], d.Zg[gi], d.xy_g[gi], Bz, Bxy, "global")
        return {"hybrid|dor": sc["dor"], "hybrid|lda": sc["lda"]}

    return [oracle, rf, hybrid]


def nested_label_using(d, fold):
    o = np.array([ORD[c] for c in d.cls])
    K_ = fold.max() + 1
    scorers = make_scorers(d)
    test, calib = {}, {}
    pred = {}
    for f in range(K_):
        t = time.time()
        qf = fold == f
        fit_f = sel.buffered_fit(d, fold, f)
        ts = {}
        for fn in scorers:
            ts.update(fn(fit_f, qf))
        cal = {k: np.full(len(d.Zp), np.nan) for k in ts if not k.startswith("_")}
        for g in range(K_):
            if g == f:
                continue
            qg = fold == g
            fit_g = sel.buffered_fit(d, fold, g) & sel.buffered_fit(d, fold, f) & (fold != f)
            cs = {}
            for fn in scorers:
                cs.update(fn(fit_g, qg))
            for k in cal:
                cal[k][qg] = cs[k]
        for k in cal:
            cut = fit_cuts(cal[k][fit_f], o[fit_f])      # 3 km buffer around fold f
            s = ts[k]
            pred.setdefault(k, np.full(len(d.Zp), -1))[qf] = np.where(
                ~np.isfinite(s), -1, np.where(s < cut[0], 0, np.where(s < cut[1], 1, 2)))
        pred.setdefault("rf_efg|argmax", np.full(len(d.Zp), -1))[qf] = ts["_rf_argmax"]
        print(f"fold {f} done in {time.time() - t:.0f}s")
    return {k: {"bacc3": bacc(p, o), "recall": per_class_recall(p, o)} for k, p in pred.items()}


# ------------------------------------------------------------ label-free nested choice
def nested_label_free(sc: pd.DataFrame, cols: list[str], fold: np.ndarray, cls: np.ndarray, xy=None):
    o = np.array([ORD[c] for c in cls])
    picks, per_fold = [], []
    for f in np.unique(fold):
        tr, te = fold != f, fold == f
        if xy is not None:
            tr = tr & (cKDTree(xy[te]).query(xy)[0] > lib.EXCL_M)
        rho = {c: spearmanr(sc[c].to_numpy()[tr], o[tr], nan_policy="omit").statistic for c in cols}
        best = max(rho, key=lambda c: -np.inf if np.isnan(rho[c]) else rho[c])
        picks.append(best)
        per_fold.append(metrics(cls[te], sc[best].to_numpy()[te]))
    agg = {k: float(np.nanmean([m[k] for m in per_fold])) for k in ("auc_is", "auc_im", "auc_ms", "rho3", "d_is")}
    return agg, pd.Series(picks).value_counts().to_dict()


def per_fold_mean(sc, col, fold, cls):
    ms = [metrics(cls[fold == f], sc[col].to_numpy()[fold == f]) for f in np.unique(fold)]
    return {k: float(np.nanmean([m[k] for m in ms])) for k in ("auc_is", "auc_im", "auc_ms", "rho3", "d_is")}


def pct(v):
    v = np.asarray(v, float)
    r = np.full(len(v), np.nan)
    ok = np.isfinite(v)
    r[ok] = rankdata(v[ok]) / ok.sum()
    return r


def main():
    d = lib.Data()
    sc_all = pd.read_parquet(OUT / "scores_2022.parquet")
    sc = sc_all[sc_all["cls"] != "converted"].reset_index(drop=True)
    assert (sc["probe"].to_numpy() == d.plots["pid"].to_numpy()).all()
    fold = sc["fold"].to_numpy()
    cls = sc["cls"].to_numpy()
    res = {}

    # (b) label-free configs only (temporal own-scores included: also label-free)
    lf = [c for c in sc.columns if c.split("|")[0] in ("global", "local", "neigh", "temporal")]
    xy = d.xy_p
    agg, picks = nested_label_free(sc, lf, fold, cls, xy)
    res["label_free_nested"] = {"metrics_mean_per_fold": agg, "picks": picks, "n_candidates": len(lf)}
    # the same chooser with the round-3 candidates added (a larger, later search)
    r3 = pd.read_parquet(OUT / "scores_round3_2022.parquet")
    r3 = r3[r3["probe"].isin(sc["probe"])].set_index("probe").loc[sc["probe"]].reset_index()
    sc3 = pd.concat([sc, r3.drop(columns="probe")], axis=1)
    lf3 = lf + [c for c in r3.columns if c.startswith("r3|")]
    agg3, picks3 = nested_label_free(sc3, lf3, fold, cls, xy)
    res["label_free_nested_with_round3"] = {"metrics_mean_per_fold": agg3, "picks": picks3, "n_candidates": len(lf3)}
    fixed = ["global|all|conv|dor", "local|all|conv|dor", "global|all|conv|mbad", "global|all|conv|axis",
             "global|stable_top50|conv|dor", "global|mbadlr_top25|conv|dor", "temporal|own|-|neg_iav"]
    res["fixed_per_fold"] = {c: per_fold_mean(sc, c, fold, cls) for c in fixed if c in sc}

    # (c) combinations: percentile-average with the probe's own stability
    comb = {}
    for base in ("global|all|conv|dor", "global|stable_top50|conv|dor", "global|mbadlr_top25|conv|dor",
                 "local|all|conv|dor"):
        if base not in sc_all:
            continue
        v = 0.5 * pct(sc_all[base]) + 0.5 * pct(sc_all["temporal|own|-|neg_iav"])
        name = f"combo|{base.split('|')[0]}_{base.split('|')[1]}+iav|-|pct"
        comb[name] = v
        m = metrics(cls, v[: len(sc)], v[len(sc):])
        m["per_fold"] = per_fold_mean(pd.DataFrame({name: v[: len(sc)]}), name, fold, cls)
        m["bacc3"] = lib.ordinal_bacc(cls, v[: len(sc)], fold, xy=d.xy_p)
        res.setdefault("combos", {})[name] = m
        print(name, {k: round(m[k], 3) for k in ("auc_is", "rho3", "d_is", "bacc3", "auc_int_vs_conv")})
    pd.DataFrame(comb).assign(probe=sc_all["probe"]).to_parquet(OUT / "combo_scores_2022.parquet", index=False)

    # (a) nested label-using mapping accuracy
    res["label_using_nested_bacc"] = nested_label_using(d, fold)
    # label-free OOF bacc for reference (cut points from other folds; scores label-free)
    res["label_free_bacc"] = {c: lib.ordinal_bacc(cls, sc[c].to_numpy(), fold, xy=xy) for c in fixed + [
        "global|stable50&mbadlr50|conv+unstable10|dor", "global|stable_top25|conv|dor"] if c in sc}
    res["label_free_bacc"]["r3|stable_top25|conv+unstable10|dor"] = lib.ordinal_bacc(
        cls, sc3["r3|stable_top25|conv+unstable10|dor"].to_numpy(), fold, xy=xy)
    (OUT / "mapping.json").write_text(json.dumps(res, indent=1, default=float))
    print(json.dumps(res, indent=1, default=float)[:4000])


if __name__ == "__main__":
    main()
