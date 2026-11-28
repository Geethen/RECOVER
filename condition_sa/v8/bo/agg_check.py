"""Combination-rule check for Supplementary Methods S8 (2026-11-21; replaces 54_/55_aggregation_* for the paper,
which used the October settings and both years).

Deployed settings (k 35, shrink 0.525, cut 0.05, old-field rule 3 km, adjacent >= 8.25 km, invaded points never
references; current national_points_v3 after the criterion-1 fix), only the combination of the sub-scores changes:
mean (deployed), min, geometric mean, harmonic mean, Zimmermann gamma (0.5), max. 2022 only. Evaluator and
protocol as whiten_check.py (nested_eval_fast: out-of-fold knndm + TWCV per bioregion; thicket training plots):
  M        = mean of the five outer-fold TWCV-weighted training-plot M values, 2022
  auc_crop = untransformed vs cropland (weighted), auc_tr = mean of cropland and built-up AUC, auc_adj, auc_inv_w;
             medians over the tested bioregions (deploy.SKIP removed), paired differences vs the mean
             (median, bootstrap 95% interval of the median, n better / worse by > 0.0005, one-sided Wilcoxon
             signed-rank p for "worse").
Run: pixi run --as-is python v8/bo/agg_check.py -> runs/nested_crit1/agg_check.json
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402

OUT = HERE / "runs" / "nested_crit1"
G = 0.5
BASE = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25, "thr": False,
        "no_inv_ref": True, "dist": False}
_orig = nf.combine


def combine(T, t):
    if not isinstance(t, str):
        return _orig(T, t)
    T = np.clip(np.stack(T).astype(np.float64), 1e-6, 1 - 1e-6)
    if t == "geo":
        return np.exp(np.log(T).mean(0))
    if t == "harm":
        return len(T) / (1 / T).sum(0)
    if t == "gamma":
        return np.prod(T, 0) ** (1 - G) * (1 - np.prod(1 - T, 0)) ** G
    if t == "max":
        return T.max(0)
    raise ValueError(t)


nf.combine = combine
RULES = {"mean": 1.0, "min": 0.0, "geo": "geo", "harm": "harm", "gamma": "gamma", "max": "max"}
C = nf.Ctx()
regions = [b for b in nf.s1.REGIONS if b not in nf.deploy.SKIP]
res = {}
for name, t in RULES.items():
    r = nf.evaluate({**BASE, "agg_t": t}, C, regions=regions)
    pj = r["plots"]
    res[name] = {"M": float(np.mean([pj[f"Jw_outer_{i}_2022"] for i in range(5)])),
                 **{c: {x["bioregion"]: x[c] for x in r["regions"] if x.get(c) is not None}
                    for c in ("auc_crop", "auc_tr", "auc_adj", "auc_inv_w")}}
    print(name, round(res[name]["M"], 4), {c: round(float(np.median(list(res[name][c].values()))), 4)
                                         for c in ("auc_crop", "auc_tr", "auc_adj", "auc_inv_w")}, flush=True)
rng = np.random.default_rng(3)
out = {"base": BASE, "n_regions": len(res["mean"]["auc_crop"]), "rows": {}}
for name, v in res.items():
    row = {"M": v["M"], "M_minus_mean": v["M"] - res["mean"]["M"]}
    for c in ("auc_crop", "auc_tr", "auc_adj", "auc_inv_w"):
        b = [x for x in res["mean"][c] if x in v[c]]
        d = np.array([v[c][x] - res["mean"][c][x] for x in b])
        row[c] = float(np.median(list(v[c].values())))
        if name != "mean" and len(d):
            bm = np.median(d[rng.integers(0, len(d), (2000, len(d)))], 1)
            p = float(wilcoxon(d, alternative="less").pvalue) if np.any(d != 0) else 1.0
            row[c + "_vs_mean"] = {"median": float(np.median(d)), "ci": [float(np.quantile(bm, .025)), float(np.quantile(bm, .975))],
                                   "better": int((d > 5e-4).sum()), "worse": int((d < -5e-4).sum()), "n": int(len(d)),
                                   "wilcoxon_p_worse": p}
    out["rows"][name] = row
(OUT / "agg_check.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out["rows"], indent=1, default=float))
