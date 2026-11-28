"""Choose the bad-pool aggregation WITHOUT the expert test points (2026-10-19, user request).

Selection evidence (54_aggregation_test.py looked at the test points first; this script does not use them to choose):
A. thicket RF training plots (2,353; SBAPP), 2022 and 2025 embeddings, terms from expert_years_scores:
   - knndm folds of the plots matched to the bioregion's abandoned points (condition.folds.knndm_folds);
     per held-out fold J(agg) - J(mean), and nested selection (pick the best aggregation on the other folds,
     score it on the held-out fold);
   - paired 5 km-cell bootstrap of J(agg) - J(mean) on all plots.
B. natural vs cropland separability, out of fold (knndm + TWCV, 54_/25_ protocol, v3 sample), every reported
   bioregion: per-region paired 10 km-cell bootstrap of AUC(agg) - AUC(mean), Wilcoxon signed-rank across regions.
Pre-stated rule: the chosen aggregation maximises training-plot J (both years), provided that national AUC is
not worse than the mean (median difference >= 0 and Wilcoxon p >= 0.05 for "worse"). Only then is the test J read.
Output: results/aggregation_cv.json. Run: V8_SUFFIX=_v3 pixi run python v8/55_aggregation_cv.py
"""
import importlib.util
import json
import time

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import lib


def load(f, n):
    s = importlib.util.spec_from_file_location(n, lib.HERE / f)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


t54 = load("54_aggregation_test.py", "t54")
a1, d25, oc, AGGS, agg = t54.a1, t54.d25, t54.oc, t54.AGGS, t54.agg
from condition.folds import knndm_folds   # noqa: E402

NB = 300


def part_a():
    S = pd.read_parquet(lib.HERE / "results" / "expert_years_scores.parquet")
    terms = ["dor_conv", "dor_adj", "dor_niaps"]
    N = pd.read_parquet(lib.HERE / "data" / f"national_points{d25.SFX}.parquet", columns=["role", "bioregion_id", "x", "y"])
    tgt = N[(N.role == "unlabelled") & (N.bioregion_id == 20)][["x", "y"]].to_numpy()
    out = {}
    for y in (2022, 2025):
        z = S[(S.year == y) & (S.set == "train") & S.consensus.isin(lib.CLS)].reset_index(drop=True)
        cls, efg, xy = z["consensus"].to_numpy(), z["efg"].to_numpy(), z[["x", "y"]].to_numpy()
        sc = {a: agg(z[terms].to_numpy().T, a) for a in AGGS}
        fr = knndm_folds(xy, tgt, seed=lib.SEED)
        fold = np.asarray(fr.fold)
        K = int(fold.max()) + 1

        def J(a, idx):
            return float(a1.Evaluator(cls[idx], efg[idx]).J(sc[a][idx]))
        per = {a: [J(a, np.flatnonzero(fold == f)) for f in range(K)] for a in AGGS}
        nested = []
        for f in range(K):
            tr = np.flatnonzero(fold != f)
            best = max(AGGS, key=lambda a: J(a, tr))
            te = np.flatnonzero(fold == f)
            nested.append({"fold": f, "pick": best, "J_pick": J(best, te), "J_mean": J("mean", te)})
        r = {"n": int(len(z)), "k_folds": K, "J_all": {a: J(a, np.arange(len(z))) for a in AGGS},
             "folds_better_than_mean": {a: int(np.sum(np.array(per[a]) > np.array(per["mean"]) + 1e-9)) for a in AGGS[1:]},
             "fold_mean_diff": {a: float(np.nanmean(np.array(per[a]) - np.array(per["mean"]))) for a in AGGS[1:]},
             "nested": nested,
             "nested_gain": float(np.nanmean([n["J_pick"] - n["J_mean"] for n in nested])),
             "boot_vs_mean": {a: a1.paired_boot(cls, efg, xy, sc[a], sc["mean"], groups=("all",))["all"] for a in AGGS[1:]}}
        out[str(y)] = r
        print(y, json.dumps({k: v for k, v in r.items() if k != "nested"}, default=float)[:900], flush=True)
        print("   nested picks:", [n["pick"] for n in nested], f"gain {r['nested_gain']:+.4f}", flush=True)
    return out


def boot_diff(y, sa, sb, w, xy, rng):
    cell = (np.floor(xy[:, 0] / 10_000) * 1e6 + np.floor(xy[:, 1] / 10_000)).astype(np.int64)
    u, inv = np.unique(cell, return_inverse=True)
    by = [np.flatnonzero(inv == i) for i in range(len(u))]
    d = []
    for _ in range(NB):
        ii = np.concatenate([by[j] for j in rng.integers(0, len(u), len(u))])
        d.append(oc.wauc(y[ii], sa[ii], w[ii]) - oc.wauc(y[ii], sb[ii], w[ii]))
    return [float(np.nanpercentile(d, 2.5)), float(np.nanpercentile(d, 97.5))]


def part_b():
    b = t54.part_b()
    rng = np.random.default_rng(lib.SEED)
    out = {"summary": {k: v for k, v in b.items() if k != "regions"}, "regions": {}}
    for a in AGGS[1:]:
        d, sig_better, sig_worse = [], 0, 0
        for name, (y, s, w, xy) in t54.STORE.items():
            if not np.isfinite(s["mean"]).any():
                continue
            full = oc.wauc(y, s[a], w) - oc.wauc(y, s["mean"], w)
            ci = boot_diff(y, s[a], s["mean"], w, xy, rng)
            out["regions"].setdefault(name, {})[a] = {"diff": full, "ci": ci}
            d.append(full)
            sig_better += ci[0] > 0
            sig_worse += ci[1] < 0
        d = np.array(d)
        out[a] = {"median_diff": float(np.median(d)), "mean_diff": float(np.mean(d)),
                  "sig_better": int(sig_better), "sig_worse": int(sig_worse),
                  "p_worse": float(wilcoxon(d, alternative="less").pvalue),
                  "p_better": float(wilcoxon(d, alternative="greater").pvalue)}
        print(a, out[a], flush=True)
    return out


def main():
    t0 = time.time()
    A, B = part_a(), part_b()
    ok = [a for a in AGGS[1:] if B[a]["median_diff"] >= 0 and B[a]["p_worse"] >= 0.05]
    score = {a: np.mean([A[y]["J_all"][a] - A[y]["J_all"]["mean"] for y in ("2022", "2025")]) for a in ok}
    pick = max(score, key=score.get) if score and max(score.values()) > 0 else "mean"
    S = pd.read_parquet(lib.HERE / "results" / "expert_years_scores.parquet")
    test = {}
    for y in (2022, 2025):
        z = S[(S.year == y) & (S.set == "test") & S.consensus.isin(lib.CLS)].reset_index(drop=True)
        ev = a1.Evaluator(z["consensus"].to_numpy(), z["efg"].to_numpy())
        T = z[["dor_conv", "dor_adj", "dor_niaps"]].to_numpy().T
        test[str(y)] = {a: float(ev.J(agg(T, a))) for a in ("mean", pick)}
    res = {"A_train_plots": A, "B_national": B, "eligible": ok, "train_gain": score, "pick": pick,
           "test_J_confirmation": test}
    (lib.HERE / "results" / f"aggregation_cv{'_orbad' if 'orbad' in AGGS else ''}.json").write_text(json.dumps(res, indent=1, default=float))
    print("eligible", ok, "train gain", {k: round(v, 4) for k, v in score.items()}, "PICK", pick)
    print("test J (read once, after the pick):", test)
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
