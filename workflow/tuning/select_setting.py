"""Applies the pre-stated selection rule of nested_search.py to every trial on all bioregions.

The pick of this rule was the earlier `nested_inv` setting. The deployed setting (v3_k25 in common/scorer.py) came from
select_setting_invaded_decisive.py.

Takes every feasible trial of the nested search (shared design plus the acquisition and snapped trials of the 5
folds) and evaluates both rules of nested_search.py on all 30 bioregions (J = mean of the 5 outer plot-fold-pair
weighted 2022 J values, which together cover all 10 plot folds). Feasible = meets the floors and the coverage
constraints. Of the settings within 0.005 of the highest invaded AUC, rule "dec" takes the highest decisive share and
rule "dist" the smallest mean neighbour distance; each pick is snapped to the grid. It also reports which neighbour
rule (geo_s) and exponent (p) the search favours: per fold, the Spearman correlation of geo_s, p and k with each
objective, the median of the last 32 acquisition trials and the settings within 0.02 of the best inner invaded AUC.
Inputs: results/tuning/nested_v3/shared.jsonl and fold<i>.jsonl (nested_search.py).
Outputs: results/tuning/nested_v3/final_pick.json.
Run: cd workflow/tuning/optenv && pixi run python ../select_setting.py
"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np
from scipy.stats import spearmanr
import nested_search as nd
sp = nd.split(); ALL = set(b for g in sp["bioregion_groups"] for b in g)
S = nd.load(nd.OUT / "shared.jsonl")
T = list(S)
for i in range(5):
    T += [t for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") in ("qlognehvi", "snapped", "snapped_dist")]
def full(t):
    v, c = nd.part_values(t, ALL, 0, "outer")
    v["J"] = float(np.mean([t["plots"][f"Jw_outer_{i}_2022"] for i in range(5)]))
    v["J_unw"] = float(np.mean([t["plots"][f"J_outer_{i}_2022"] for i in range(5)]))
    return v, c
P = list(nd.SPACE)
fmt = lambda v: " ".join(f"{o} {v[o]:.3f}" for o in nd.OBJ + ["d_good", "d_bad"])  # noqa: E731
cand = []
for t in T:
    if "error" in t:
        continue
    v, c = full(t)
    if nd.ok_cons(c) and nd.meets_floors(v):
        cand.append((v, t))
    if t.get("source") == "deployed":
        print("pre-opt", fmt(v))
print(len(T), "configs,", len(cand), "feasible on all data")
best = max(v["auc_inv"] for v, _ in cand)
near = [(v, t) for v, t in cand if v["auc_inv"] >= best - 0.005]
dk = lambda v: v["d_mean"] if np.isfinite(v["d_mean"]) else np.inf  # noqa: E731
out = {}
for rule, key in (("dec", lambda x: (-round(x[0]["dec"], 3), dk(x[0]), x[1]["params"]["p"], abs(x[1]["params"]["old_km"] - 3.0))),
                  ("dist", lambda x: (dk(x[0]), x[1]["params"]["p"], abs(x[1]["params"]["old_km"] - 3.0)))):
    ns = sorted(near, key=key)
    print(f"rule {rule}:")
    for v, t in ns:
        print(" ", t.get("source")[:6], " ".join(f"{k}={t['params'][k]:.3g}" for k in P), "|", fmt(v))
    out[rule] = {"unsnapped": ns[0][1]["params"], "snapped": nd.snap(ns[0][1]["params"]), "all_data": ns[0][0]}
    print(" pick ->", json.dumps(out[rule]["snapped"]))
# what the search favours
fav = {}
for i in range(5):
    A = [t for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") == "qlognehvi" and "error" not in t]
    TT = S + A
    rows = []
    for t in TT:
        if "error" in t:
            continue
        v, c = nd.inner_of(t, i, sp)
        rows.append((t["params"], v, nd.ok_cons(c) and nd.meets_floors(v)))
    feas = [r for r in rows if r[2]]
    bi = max(r[1]["auc_inv"] for r in feas)
    top = [r for r in feas if r[1]["auc_inv"] >= bi - 0.02]
    rho = {f"{x}~{o}": float(spearmanr([r[0][x] for r in rows], [r[1][o] for r in rows], nan_policy="omit")[0])
           for x in ("geo_s", "p", "k") for o in ("J", "auc_tr", "auc_inv", "auc_adj", "dec")}
    fav[i] = {"n_feasible": len(feas), "late_acq_median": {x: float(np.median([t["params"][x] for t in A[-32:]])) for x in ("geo_s", "p", "k")},
              "feasible_median": {x: float(np.median([r[0][x] for r in feas])) for x in ("geo_s", "p", "k")},
              "top_inv_0.02": [{x: r[0][x] for x in ("geo_s", "p", "k")} for r in top], "spearman": rho}
    print("fold", i, json.dumps({k: v for k, v in fav[i].items() if k != "top_inv_0.02"}), flush=True)
    print("   top (inv within 0.02):", [(round(r["geo_s"], 2), round(r["p"], 1), r["k"]) for r in fav[i]["top_inv_0.02"]])
out["favoured"] = fav
(nd.OUT / "final_pick.json").write_text(json.dumps(out, indent=1, default=float))
