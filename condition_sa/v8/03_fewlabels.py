"""v8 experiment 3: how many labelled plots does it take to pick good national
references?

Other vegetation types will not have 2,353 plots. Here only n plots per class
(intact, severe; moderate never used) are drawn from the other knndm folds and
used three ways, all scored out of fold on every plot:

  oracle   good = the n intact plots, bad = the n severe plots (DoR / axis / LDA)
  hybrid   a random forest (intact vs severe) on the 2n plots ranks the national
           natural points; good = its top 10%, bad = converted land + its bottom
           40% (the ~3.5k / ~16k split the full-label hybrid of 01 lands on)
  rf       the same forest's p(intact) on the plots directly

R draws per n. Output: v8/results/fewlabels.parquet
"""
from __future__ import annotations

import importlib.util
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

import lib
from lib import axis_score, knn_global, metrics

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)

R = 5
SIZES = [10, 25, 50, 100, 200, None]


def one_draw(d, fold, n, seed):
    rng = np.random.default_rng(seed)
    keys = ["oracle_dor", "oracle_axis", "oracle_lda", "hybrid_dor", "hybrid_axis", "hybrid_lda", "rf"]
    out = {k: np.full(len(d.Zp), np.nan, np.float32) for k in keys}
    for f in range(fold.max() + 1):
        q = fold == f
        fit = sel.buffered_fit(d, fold, f)
        gi = np.flatnonzero(fit & (d.cls == "intact"))
        bi = np.flatnonzero(fit & (d.cls == "severe"))
        if n is not None:
            gi, bi = rng.choice(gi, n, replace=False), rng.choice(bi, n, replace=False)
        Z = d.Zp[q]
        G, B = d.Zp[gi], d.Zp[bi]
        k = min(lib.K, len(G))       # n < K: k = n (mean over all refs), documented
        mg = knn_global(Z, G, [[]] * len(Z), k=k)
        mb = knn_global(Z, B, [[]] * len(Z), k=k)
        out["oracle_dor"][q] = mb / (mg + mb + lib.EPS)
        out["oracle_axis"][q] = axis_score(Z, G, B, "axis")  # n < 10: abstains (MIN_POOL)
        out["oracle_lda"][q] = axis_score(Z, G, B, "lda")
        X = np.vstack([G, B])
        y = np.r_[np.ones(len(G)), np.zeros(len(B))]
        rf = RandomForestClassifier(n_estimators=300, max_features="sqrt", random_state=seed,
                                    n_jobs=-1).fit(X, y)
        out["rf"][q] = rf.predict_proba(Z)[:, 1]
        pg = rf.predict_proba(d.Zg)[:, 1]
        order = np.argsort(-pg, kind="stable")          # ranked counts: disjoint, tie-proof
        top = order[: int(0.10 * len(pg))]
        low = order[-int(0.40 * len(pg)):]
        Bz, Bxy = np.vstack([d.Zb, d.Zg[low]]), np.vstack([d.xy_b, d.xy_g[low]])
        sc = sel.score_config(Z, d.xy_p[q], d.Zg[top], d.xy_g[top], Bz, Bxy, "global")
        out["hybrid_dor"][q], out["hybrid_axis"][q], out["hybrid_lda"][q] = sc["dor"], sc["axis"], sc["lda"]
    return out


def main():
    d = lib.Data()
    fold = d.folds().fold
    rows = []
    for n in SIZES:
        t = time.time()
        reps = R if n is not None else 1
        draws = [one_draw(d, fold, n, 500 + r) for r in range(reps)]
        for k in draws[0]:
            ms = [metrics(d.cls, dr[k]) for dr in draws]
            row = {"n_per_class": n if n is not None else -1, "method": k}
            for key in ("auc_is", "auc_im", "auc_ms", "rho3", "d_is"):
                v = np.array([m[key] for m in ms])
                row[key], row[key + "_sd"] = float(np.nanmean(v)), float(np.nanstd(v))
            rows.append(row)
        df = pd.DataFrame(rows[-len(draws[0]):])
        print(f"n={n} ({time.time() - t:.0f}s)\n" +
              df[["method", "auc_is", "auc_is_sd", "rho3", "d_is"]].round(3).to_string(index=False))
    pd.DataFrame(rows).to_parquet(lib.HERE / "results" / "fewlabels.parquet", index=False)


if __name__ == "__main__":
    main()
