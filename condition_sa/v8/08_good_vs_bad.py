"""v8 experiment 8: do the thicket reference rules also help the national
natural-vs-cropland separation, in Albany Thicket and in the other bioregions?

The national run's own check is: score natural ("good") and cropland points,
out of fold, and ask how well the score separates them. Here that check is
repeated per bioregion with the reference rules from 01-05b:

  baseline            good = all natural, bad = all converted (crop + built-up)
  stable25            good = 25% of natural points with the least inter-annual change
  conv+unstable10     bad  = converted + the 10% most variable natural points
  stable25+unstable10 both (the best thicket rule)
  ... _1721           same, with stability judged on 2017-2021 only

Everything is out of fold: geographic knndm folds of the labelled points
(natural + cropland), matched to the bioregion's abandoned points (the map's
prediction locations), as the national run. For held-out fold f the reference
pools, and the stability quantiles that pick from them, use only the other
folds' points (built-up points are never labelled, so always in the bad pool);
any reference within 3 km of a probe is excluded. Scores: DoR (k = 25) and LDA.

Metrics are TWCV-weighted (Brenning & Suesse 2026, knndm.twcv_weights: held-out
points raked so their prediction-distance distribution matches the abandoned
points' distance to the nearest labelled point, shrink 0.2); unweighted too.

Data: v8/data/national_points.parquet (national block sample, ~40 bioregions)
and, as a denser second look at Albany Thicket, the thicket blocks
(v8/data/points.parquet, bioregion 20 only).
Output: v8/results/goodbad_bioregions.parquet
"""
from __future__ import annotations

import importlib.util
import sys
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.metrics import roc_auc_score

import lib
from lib import EMB, cohen_d

spec = importlib.util.spec_from_file_location("sel", lib.HERE / "01_selection.py")
sel = importlib.util.module_from_spec(spec)
spec.loader.exec_module(sel)
sys.path.insert(0, str(lib.HERE.parent / "pipeline" / "src"))
from condition.folds import knndm_folds        # noqa: E402
from condition.whiten import fit_whitener      # noqa: E402
import knndm                                   # noqa: E402

OUT = lib.HERE / "results"
MIN_LAB, MIN_ABAND = 40, 20
NEAR_M = 50_000           # "neighbouring" other-bioregion naturals: within 50 km of this bioregion's points
OTHER_CAP = 5_000
PROBE_CAP = 6_000          # labelled natural points scored per region (all cropland points are)


def wauc(y, s, w):
    ok = np.isfinite(s)
    if y[ok].sum() < 5 or (~y[ok]).sum() < 5:
        return np.nan
    return float(roc_auc_score(y[ok], s[ok], sample_weight=None if w is None else w[ok]))


def youden(s, y):
    """Threshold maximising sensitivity + specificity (natural = positive)."""
    o = np.argsort(s)
    s, y = s[o], y[o]
    npos, nneg = y.sum(), (~y).sum()
    # cut between i-1 and i: below = predicted converted
    neg_below = np.cumsum(~y)
    pos_below = np.cumsum(y)
    j = (npos - pos_below) / npos + neg_below / nneg
    i = int(np.argmax(j))
    return float((s[i] + s[min(i + 1, len(s) - 1)]) / 2)


def wd(y, s, w):
    """Weighted Cohen's d, natural minus cropland."""
    ok = np.isfinite(s)
    a, b = ok & y, ok & ~y
    if a.sum() < 5 or b.sum() < 5:
        return np.nan
    if w is None:
        return cohen_d(s[a], s[b])
    ma, mb = np.average(s[a], weights=w[a]), np.average(s[b], weights=w[b])
    va = np.average((s[a] - ma) ** 2, weights=w[a])
    vb = np.average((s[b] - mb) ** 2, weights=w[b])
    return float((ma - mb) / np.sqrt((va + vb) / 2 + 1e-12))


def region(name, df, rng, others=None):
    t0 = time.time()
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good = role == "good"
    aband = role == "unlabelled"
    if good.sum() < MIN_LAB or crop.sum() < MIN_LAB or aband.sum() < MIN_ABAND:
        return None
    dom = good | aband
    W = fit_whitener(df.loc[dom, EMB].to_numpy(np.float32), seed=lib.SEED)
    Z = W(df[EMB].to_numpy(np.float32))
    xy = df[["x", "y"]].to_numpy()
    lab = np.flatnonzero(good | crop)
    fr = knndm_folds(xy[lab], xy[aband], seed=lib.SEED)
    fold_lab = fr.fold
    tw = knndm.twcv_weights(xy[lab], xy[aband], fold_lab)
    fold = np.full(len(df), -1)
    fold[lab] = fold_lab
    wt = np.full(len(df), np.nan)
    wt[lab] = tw.weights
    # which labelled points get scored: all cropland, natural capped
    probe = crop.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= PROBE_CAP else rng.choice(gi, PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    iav = {"": -df["iav"].to_numpy(), "_1721": -df["iav_1721"].to_numpy()}

    rules = {}
    for sfx, st in iav.items():
        rules[f"stable25{sfx}"] = ("stable25", None, st)
        rules[f"conv+unstable10{sfx}"] = (None, "unstable10", st)
        rules[f"stable25+unstable10{sfx}"] = ("stable25", "unstable10", st)
    rules = {"baseline": (None, None, None), **{k: v for k, v in rules.items() if not (k.endswith("_1721") and k.startswith("conv"))}}
    rules = {k: (*v, None) for k, v in rules.items()}
    # natural points of OTHER bioregions as an extra bad end ("not this ecosystem")
    Zo = xyo = None
    ext = {}
    if others is not None and len(others):
        Zo = W(others[EMB].to_numpy(np.float32))
        xyo = others[["x", "y"]].to_numpy()
        dn, _ = cKDTree(xy).query(xyo)
        near = np.flatnonzero(dn < NEAR_M)
        ext["near"] = near if len(near) <= OTHER_CAP else rng.choice(near, OTHER_CAP, replace=False)
        ext["all"] = rng.choice(len(Zo), min(OTHER_CAP, len(Zo)), replace=False)
        st = iav[""]
        if len(ext["near"]) >= lib.K:
            rules["conv+other_near"] = (None, None, None, "near")
            rules["stable25+other_near"] = ("stable25", None, st, "near")
            rules["stable25+unstable10+other_near"] = ("stable25", "unstable10", st, "near")
        rules["conv+other_all"] = (None, None, None, "all")
    scores = {(r, sc): np.full(len(df), np.nan) for r in rules for sc in ("dor", "lda")}
    for f in range(fr.k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        g_pool = np.flatnonzero(good & (fold != f))
        b_pool = np.flatnonzero((crop & (fold != f)) | built)
        for r, (gsel, bsel, st, ex) in rules.items():
            G, B = g_pool, b_pool
            if st is not None:
                v = st[g_pool]
                if bsel:
                    lo = g_pool[v <= np.nanquantile(v, 0.10)]
                    B = np.concatenate([b_pool, lo])
                    G = np.setdiff1d(G, lo)
                if gsel:
                    G = np.intersect1d(G, g_pool[v >= np.nanquantile(v, 0.75)])
            BZ, Bxy = Z[B], xy[B]
            if ex is not None:
                BZ, Bxy = np.vstack([BZ, Zo[ext[ex]]]), np.vstack([Bxy, xyo[ext[ex]]])
            out = sel.score_config(Z[q], xy[q], Z[G], xy[G], BZ, Bxy, "global", lines=("lda",))
            for sc in ("dor", "lda"):
                scores[(r, sc)][q] = out[sc]
    # The recommendation: plain pools decide natural vs converted (Youden threshold
    # fitted on the OTHER folds' out-of-fold baseline scores), the stability rules
    # only rank what passes. Every gated-out point ranks below every passing one.
    gate_fail = []
    for sc, cname, oname in (("dor", "stable25+unstable10", "two_stage"),
                             ("dor", "stable25+unstable10+other_near", "two_stage_other")):
        if (cname, sc) not in scores:
            continue
        T, C = scores[("baseline", sc)], scores[(cname, sc)]
        O = np.full(len(df), np.nan)
        for f in range(fr.k):
            te = probe & (fold == f)
            tr = probe & (fold >= 0) & (fold != f) & np.isfinite(T)
            if not te.any():
                continue
            thr = youden(T[tr], good[tr])
            Cf = np.where(np.isfinite(C[te]), C[te], T[te])
            O[te] = np.where(T[te] >= thr, 10.0 + Cf, T[te])
            if oname == "two_stage":
                gate_fail.append((T[te & good] < thr).mean())
        scores[(oname, sc)] = O
    # descriptors of the bioregion (label-free except natural/cropland roles)
    T = scores[("baseline", "dor")]
    mn = probe & good & np.isfinite(T)
    mc = probe & crop & np.isfinite(T)
    iv = df["iav"].to_numpy()
    lo10 = mn & (iv >= np.nanquantile(iv[good], 0.90))
    desc = {"nat_iav_med": float(np.median(iv[good])), "crop_iav_med": float(np.median(iv[crop])),
            "auc_iav_nat_vs_crop": float(roc_auc_score(np.r_[np.ones(good.sum()), np.zeros(crop.sum())],
                                                       -np.r_[iv[good], iv[crop]])),
            "rho_T_stability_nat": float(pd.Series(T[mn]).corr(pd.Series(-iv[mn]), method="spearman")),
            "unstable_position": float((np.median(T[lo10]) - np.median(T[mc])) / (np.median(T[mn]) - np.median(T[mc]))),
            "nat_dispersion": float(np.mean(1 - Z[good] @ lib.unit(Z[good].mean(0)))),
            "gate_fail_nat": float(np.mean(gate_fail)) if gate_fail else np.nan,
            "n_other_near": int(len(ext.get("near", [])))}
    rows = []
    m = probe & (fold >= 0)
    y = good[m]
    for (r, sc), v in scores.items():
        s = v[m]
        per_fold = [wauc(good[m & (fold == f)], v[m & (fold == f)], wt[m & (fold == f)]) for f in range(fr.k)]
        rows.append({"region": name, "rule": r, "scorer": sc,
                     "auc_twcv": wauc(y, s, wt[m]), "auc": wauc(y, s, None),
                     "d_twcv": wd(y, s, wt[m]), "d": wd(y, s, None),
                     "per_fold_auc_twcv": per_fold,
                     "n_natural": int(y.sum()), "n_crop": int((~y).sum()), "n_aband": int(aband.sum()),
                     "knndm_W": fr.W, "ess_frac": knndm.weight_diagnostics(tw.weights)["ess_fraction"], **desc})
    base = {sc: next(r for r in rows if r["rule"] == "baseline" and r["scorer"] == sc) for sc in ("dor", "lda")}
    for r in rows:
        b = base[r["scorer"]]
        r["d_auc_twcv"] = r["auc_twcv"] - b["auc_twcv"]
        diffs = np.array(r["per_fold_auc_twcv"]) - np.array(b["per_fold_auc_twcv"])
        r["folds_better"] = int(np.nansum(diffs > 1e-9))
        r["folds_worse"] = int(np.nansum(diffs < -1e-9))
    br = next(r for r in rows if r["rule"] == "stable25+unstable10" and r["scorer"] == "dor")
    print(f"{name:>8}: nat {int(y.sum()):5d} crop {int((~y).sum()):5d} aband {int(aband.sum()):5d}  "
          f"DoR AUC base {base['dor']['auc_twcv']:.3f} -> best rule {br['auc_twcv']:.3f}  "
          f"({time.time() - t0:.0f}s)")
    return rows


def main():
    rng = np.random.default_rng(lib.SEED)
    N = pd.read_parquet(lib.HERE / "data" / "national_points.parquet")
    rows = []
    for b, df in N.groupby("bioregion_id"):
        oth = N[(N["bioregion_id"] != b) & (N["role"] == "good")]
        r = region(str(int(b)), df.reset_index(drop=True), rng, oth)
        if r:
            rows += r
    T = pd.read_parquet(lib.HERE / "data" / "points.parquet")
    T = T[(T["set"] == "national") & (T["bioregion_id"] == 20)].reset_index(drop=True)
    oth = N[(N["bioregion_id"] != 20) & (N["role"] == "good")]
    r = region("20-thicket-blocks", T, rng, oth)
    if r:
        rows += r
    res = pd.DataFrame(rows)
    res.to_parquet(OUT / "goodbad_bioregions.parquet", index=False)
    piv = res.pivot_table(index="region", columns=["scorer", "rule"], values="auc_twcv")
    with pd.option_context("display.width", 300, "display.max_columns", 50, "display.max_rows", 100):
        print(piv["dor"].round(3).to_string())
        print(piv["lda"].round(3).to_string())
        print(res.groupby(["scorer", "rule"])["d_auc_twcv"].describe().round(4).to_string())


if __name__ == "__main__":
    main()
