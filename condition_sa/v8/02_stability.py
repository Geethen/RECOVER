"""v8 experiment 2: how much do the kNN ratio (DoR) and the centroid line (axis,
LDA) depend on WHICH references, and HOW MANY, they are given?

Two reference settings:
  plots     good = intact plots, bad = severe plots of the other knndm folds,
            same EFG (the oracle of 01); n per class per EFG subsampled
  national  good = all national natural points, bad = converted points
            (the label-free baseline of 01); n per pool subsampled

For each n, R random draws. Reported per scorer:
  * AUC intact vs severe, Spearman with the class order, Cohen's d intact vs
    severe, out-of-fold 3-class balanced accuracy: mean and sd over draws
  * stability: mean pairwise Spearman between the draws' plot scores
And one non-random split: references only from the west half vs only from the
east half of the region (split at the median easting of the references) --
the Spearman between the two score sets says how much the answer depends on
where the references happen to come from.

Output: v8/results/stability_<setting>.parquet
"""
from __future__ import annotations

import importlib.util
import time

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

import lib
from lib import axis_score, knn_global, metrics, ordinal_bacc

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)

R = 10
OUT = lib.HERE / "results"


def plot_scores(d, fold, rng, n, split=None):
    """OOF scores of every plot from intact/severe plot pools of size n per EFG."""
    out = {k: np.full(len(d.Zp), np.nan, np.float32) for k in ("dor", "axis", "lda")}
    xmid = np.median(d.xy_p[:, 0])
    for f in range(fold.max() + 1):
        q = fold == f
        for e in np.unique(d.efg):
            qe = q & (d.efg == e)
            if not qe.any():
                continue
            fe = sel.buffered_fit(d, fold, f) & (d.efg == e)
            if split == "west":
                fe &= d.xy_p[:, 0] < xmid
            elif split == "east":
                fe &= d.xy_p[:, 0] >= xmid
            gi = np.flatnonzero(fe & (d.cls == "intact"))
            bi = np.flatnonzero(fe & (d.cls == "severe"))
            if n is not None:
                gi = rng.choice(gi, min(n, len(gi)), replace=False)
                bi = rng.choice(bi, min(n, len(bi)), replace=False)
            Z = d.Zp[qe]
            G, B = d.Zp[gi], d.Zp[bi]
            k = min(lib.K, len(gi), len(bi))
            mg = knn_global(Z, G, [[]] * len(Z), k=k)
            mb = knn_global(Z, B, [[]] * len(Z), k=k)
            out["dor"][qe] = mb / (mg + mb + lib.EPS)
            out["axis"][qe] = axis_score(Z, G, B, "axis")
            out["lda"][qe] = axis_score(Z, G, B, "lda")
    return out


def national_scores(d, rng, n, split=None):
    Zq, xyq = d.Zp, d.xy_p
    gi, bi = np.arange(len(d.Zg)), np.arange(len(d.Zb))
    if split is not None:
        xm = np.median(d.xy_p[:, 0])          # one meridian for every pool
        if split == "west":
            gi, bi = gi[d.xy_g[:, 0] < xm], bi[d.xy_b[:, 0] < xm]
        else:
            gi, bi = gi[d.xy_g[:, 0] >= xm], bi[d.xy_b[:, 0] >= xm]
    if n is not None:
        gi = rng.choice(gi, min(n, len(gi)), replace=False)
        bi = rng.choice(bi, min(n, len(bi)), replace=False)
    sc = sel.score_config(Zq, xyq, d.Zg[gi], d.xy_g[gi], d.Zb[bi], d.xy_b[bi], "global")
    sc.pop("mbad")
    return sc


def evaluate(setting, fn, sizes, d, fold):
    rows = []
    for n in sizes:
        t = time.time()
        draws = [fn(np.random.default_rng(1000 + r), n) for r in range(R if n is not None else 1)]
        for sc in draws[0]:
            ms = [metrics(d.cls, dr[sc]) for dr in draws]
            ba = [ordinal_bacc(d.cls, dr[sc], fold) for dr in draws]
            V = np.array([dr[sc] for dr in draws])
            if len(draws) > 1:
                ok = np.isfinite(V).all(0)
                rho = [spearmanr(V[i, ok], V[j, ok]).statistic
                       for i in range(len(V)) for j in range(i + 1, len(V))]
                stab = float(np.mean(rho))
            else:
                stab = np.nan
            row = {"setting": setting, "n": n if n is not None else -1, "scorer": sc,
                   "stability_rho": stab}
            for key in ("auc_is", "auc_im", "auc_ms", "rho3", "d_is"):
                v = np.array([m[key] for m in ms])
                row[key], row[key + "_sd"] = float(np.nanmean(v)), float(np.nanstd(v))
            row["bacc3"], row["bacc3_sd"] = float(np.mean(ba)), float(np.std(ba))
            rows.append(row)
        print(f"{setting} n={n}: " + "  ".join(
            f"{r['scorer']} auc={r['auc_is']:.3f}±{r['auc_is_sd']:.3f} d={r['d_is']:.2f} "
            f"stab={r['stability_rho']:.3f}" for r in rows[-3:]) + f"  ({time.time() - t:.0f}s)")
    # west-only vs east-only references
    w, e = fn(None, None, "west"), fn(None, None, "east")
    for sc in w:
        ok = np.isfinite(w[sc]) & np.isfinite(e[sc])
        mw, me = metrics(d.cls, w[sc]), metrics(d.cls, e[sc])
        rows.append({"setting": setting, "n": -2, "scorer": sc,
                     "stability_rho": float(spearmanr(w[sc][ok], e[sc][ok]).statistic),
                     "auc_is": mw["auc_is"], "auc_is_sd": abs(mw["auc_is"] - me["auc_is"]),
                     "d_is": mw["d_is"], "d_is_sd": abs(mw["d_is"] - me["d_is"]),
                     "rho3": mw["rho3"], "rho3_sd": abs(mw["rho3"] - me["rho3"])})
        print(f"{setting} west-vs-east {sc}: rho={rows[-1]['stability_rho']:.3f} "
              f"auc west {mw['auc_is']:.3f} east {me['auc_is']:.3f}")
    return rows


def main():
    OUT.mkdir(exist_ok=True)
    d = lib.Data()
    fold = d.folds().fold

    def fp(rng, n, split=None):
        return plot_scores(d, fold, rng if rng is not None else np.random.default_rng(0), n, split)

    def fn(rng, n, split=None):
        return national_scores(d, rng if rng is not None else np.random.default_rng(0), n, split)

    rows = evaluate("plots", fp, [25, 50, 100, 200, 400, None], d, fold)
    pd.DataFrame(rows).to_parquet(OUT / "stability_plots.parquet", index=False)
    rows = evaluate("national", fn, [100, 500, 2000, 8000, None], d, fold)
    pd.DataFrame(rows).to_parquet(OUT / "stability_national.parquet", index=False)


if __name__ == "__main__":
    main()
