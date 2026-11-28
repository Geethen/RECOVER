"""How should the three bad-pool DoRs be combined? (2026-10-19, user question)

The deployed score is the equal-weight MEAN of the end-member DoRs (converted, adjacent-bioregion naturals,
core NIAPS where >= 25 points). 20_autoresearch compared pooled / weighted mean / min on the thicket training
plots only (matched designs: mean - min +0.003 J, noise). Here the deployed design is held fixed and only the
aggregation of its terms changes:
  mean     arithmetic mean (deployed)            compensatory
  min      worst end-member (fuzzy AND)          a pixel is only as good as its closest failure mode
  geo      geometric mean (= fuzzy product rank) partly compensatory
  harm     harmonic mean                         between geo and min
  gamma    Zimmermann gamma operator, g = 0.5:   (prod x)^(1-g) * (1 - prod(1-x))^g
  max      best end-member (fuzzy OR)            contrast only
  orbad    fuzzy OR of "bad" memberships (V8_AGG_ORBAD=1 only; user idea, 2026-10-19): a term is bad to the
           degree it falls below 0.5, b = clip(1 - 2x, 0, 1); algebraic sum B = 1 - prod(1 - b); score = 1 - B
           = prod(min(1, 2x)). Terms >= 0.5 do not count, so pixels with every term >= 0.5 tie at 1.
A. thicket expert labels: J on the test and training points, 2022 and 2025 (terms from expert_years_scores),
   paired 5 km-cell bootstrap of J(agg) - J(mean) (20_autoresearch.paired_boot).
B. every reported bioregion: natural vs cropland, out of fold (knndm + TWCV, the 25_ protocol), weighted AUC.
Output: results/aggregation_test.json. Run: pixi run python v8/54_aggregation_test.py
"""
import importlib.util
import json
import os
import time

import numpy as np
import pandas as pd

import lib
from lib import EMB


def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


a1 = load("20_autoresearch.py", "a1")
d25 = load("25_deploy_all_bioregions.py", "d25")
oc = d25.oc
G = 0.5


def agg(T, how):
    """T: (n_terms, n) sub-scores in (0, 1)."""
    T = np.clip(np.asarray(T, float), 1e-6, 1 - 1e-6)
    if how == "mean":
        return T.mean(0)
    if how == "min":
        return T.min(0)
    if how == "max":
        return T.max(0)
    if how == "geo":
        return np.exp(np.log(T).mean(0))
    if how == "harm":
        return len(T) / (1 / T).sum(0)
    if how == "gamma":
        return np.prod(T, 0) ** (1 - G) * (1 - np.prod(1 - T, 0)) ** G
    if how == "orbad":
        b = np.clip(1 - 2 * T, 0, 1)
        return 1 - (1 - np.prod(1 - b, 0))
    raise ValueError(how)


AGGS = ["mean", "min", "geo", "harm", "gamma", "max"] + (["orbad"] if os.environ.get("V8_AGG_ORBAD") == "1" else [])
STORE = {}


def part_a():
    S = pd.read_parquet(lib.HERE / "results" / "expert_years_scores.parquet")
    terms = [c for c in ("dor_conv", "dor_adj", "dor_niaps") if c in S and S[c].notna().any()]
    out = {"terms": terms}
    for y in (2022, 2025):
        for st in ("test", "train"):
            z = S[(S.year == y) & (S.set == st) & S.consensus.isin(lib.CLS)].reset_index(drop=True)
            T = z[terms].to_numpy().T
            ev = a1.Evaluator(z["consensus"].to_numpy(), z["efg"].to_numpy())
            sc = {a: agg(T, a) for a in AGGS}
            r = {a: float(ev.J(sc[a])) for a in AGGS}
            if st == "test":
                for a in AGGS[1:]:
                    b = a1.paired_boot(z["consensus"].to_numpy(), z["efg"].to_numpy(), z[["x", "y"]].to_numpy(),
                                       sc[a], sc["mean"], groups=("all",))
                    r[f"{a}_minus_mean"] = b["all"] if "all" in b else b
            out[f"{y}_{st}"] = r
            print(y, st, {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()}, flush=True)
    return out


def region(name, target, df, oth_all, oth_u, adj, rng):
    """25_ region(), deployed rule only, keeping the terms so every aggregation is scored on the same folds."""
    role = df["role"].to_numpy()
    crop = df["cultivated_test"].to_numpy().astype(bool) & (role == "bad")
    good, aband = role == "good", role == "unlabelled"
    if good.sum() < oc.MIN_LAB or crop.sum() < oc.MIN_LAB or aband.sum() < oc.MIN_ABAND:
        return None
    X, xy = df[EMB].to_numpy(np.float32), df[["x", "y"]].to_numpy()
    keep_o = (oth_all["bioregion_id"] != target).to_numpy()
    oth = oth_all[keep_o].reset_index(drop=True)
    Xo_u, xyo = oth_u[keep_o], oth[["x", "y"]].to_numpy()
    X_u = d25.unit_rows(X)
    core = df["niaps_frac3"].to_numpy() > 1 - 1e-6
    use_niaps = int(core.sum()) >= d25.MIN_NIAPS
    lab = np.flatnonzero(good | crop)
    fr_fold, fr_k, _, tw_weights = d25.folds_and_weights(name, xy[lab], xy[aband])
    fold = np.full(len(df), -1)
    fold[lab] = fr_fold
    wt = np.full(len(df), np.nan)
    wt[lab] = tw_weights
    if min(int(((good | aband) & (fold != f)).sum()) for f in range(fr_k)) < d25.MIN_WHITEN:
        return None
    probe = crop.copy()
    gi = np.flatnonzero(good)
    probe[gi if len(gi) <= oc.PROBE_CAP else rng.choice(gi, oc.PROBE_CAP, replace=False)] = True
    built = (role == "bad") & ~crop
    iav = df["iav"].to_numpy(float)
    S = {a: np.full(len(df), np.nan) for a in AGGS}
    nterm = np.zeros(len(df), int)
    for f in range(fr_k):
        q = np.flatnonzero(probe & (fold == f))
        if not len(q):
            continue
        W = d25.fit_whitener(X[(good | aband) & (fold != f)], seed=lib.SEED)
        Z, Zo = d25.unit_rows((X_u - W.mu) @ W.W), d25.unit_rows((Xo_u - W.mu) @ W.W)
        sel, _ = oc.select_other(target, Z[good & (fold != f)], oth, Zo, adj, rng)
        ia = sel["D10_adj"]
        Gi = np.flatnonzero(good & (fold != f))
        Bi = np.flatnonzero((crop & (fold != f)) | built)
        tk = lambda idx: oc.topk(Z[q], xy[q], Z[idx], xy[idx])    # noqa: E731
        st = Gi[iav[Gi] <= np.nanquantile(iav[crop & (fold != f)], d25.CUT)]
        if len(st) < d25.MIN_STABLE:
            continue
        mG = oc.mk(tk(st))
        terms = [oc.dor(mG, oc.mk(tk(Bi)))]
        if len(ia) >= lib.K:
            terms.append(oc.dor(mG, oc.mk(oc.topk(Z[q], xy[q], Zo[ia], xyo[ia]))))
        if use_niaps:
            cn = np.flatnonzero(core & (fold != f))
            if len(cn) >= lib.K:
                terms.append(oc.dor(mG, oc.mk(tk(cn))))
        for a in AGGS:
            S[a][q] = agg(terms, a)
        nterm[q] = len(terms)
    m = probe & (fold >= 0)
    y = good[m]
    STORE[name] = (y, {a: S[a][m] for a in AGGS}, wt[m], xy[m])       # for paired bootstraps (55_)
    row = {"region": name, "n_terms": int(np.median(nterm[m])) if m.any() else 0}
    for a in AGGS:
        row[a] = oc.wauc(y, S[a][m], wt[m])
    print(f"{name:>6}: " + " ".join(f"{a} {row[a]:.4f}" for a in AGGS) + f"  terms {row['n_terms']}", flush=True)
    return row


def part_b():
    rng = np.random.default_rng(lib.SEED)
    R, D, ids, tf = oc.core_grid()
    adj = oc.adjacency(R, ids)
    N = pd.read_parquet(lib.HERE / "data" / f"national_points{d25.SFX}.parquet")
    N = N.merge(pd.read_parquet(lib.HERE / "data" / f"niaps_national{d25.SFX}.parquet")[["pid", "niaps_frac3"]],
                on="pid", how="left")
    N["niaps_frac3"] = N["niaps_frac3"].fillna(0.0)
    N["core_km"] = oc.core_km(N, R, D, ids, tf)
    oth_all = N[N["role"] == "good"].reset_index(drop=True)
    oth_u = d25.unit_rows(oth_all[EMB].to_numpy(np.float32))
    rows = []
    for b, df in N.groupby("bioregion_id"):
        if int(b) in d25.SKIP:
            continue
        r = region(str(int(b)), int(b), df.reset_index(drop=True), oth_all, oth_u, adj, rng)
        if r:
            rows.append(r)
    R_ = pd.DataFrame(rows).dropna(subset=["mean"])
    out = {"n_regions": int(len(R_)), "median_auc": {a: float(R_[a].median()) for a in AGGS},
           "min_auc": {a: float(R_[a].min()) for a in AGGS}}
    for a in AGGS[1:]:
        d = R_[a] - R_["mean"]
        out[f"{a}_minus_mean"] = {"median": float(d.median()), "better": int((d > 5e-4).sum()),
                                  "worse": int((d < -5e-4).sum()), "worst": float(d.min()), "best": float(d.max())}
    out["regions"] = R_.to_dict("records")
    return out


def main():
    t0 = time.time()
    res = {"A_thicket": part_a(), "B_national": part_b()}
    (lib.HERE / "results" / "aggregation_test.json").write_text(json.dumps(res, indent=1, default=float))
    b = res["B_national"]
    print(json.dumps({k: v for k, v in b.items() if k != "regions"}, indent=1, default=float))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
