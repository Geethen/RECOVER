"""Dump of configs with invaded AUC >= .75 and transformed AUC >= .91 (user, 11 Nov) for the precision tie-break. Derived from nested_inv_pick.py.
Pre-stated rule on ALL data over every configuration of runs/nested_inv (all 31 bioregions; J = mean of the
5 outer plot-fold-pair weighted J values, which together cover all 10 plot folds)."""
import sys, json
sys.path.insert(0, r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8\bo")
import numpy as np
import nested_driver_inv as nd
sp = nd.split(); ALL = set(b for g in sp["bioregion_groups"] for b in g)
T = nd.load(nd.OUT / "shared.jsonl")
for i in range(5):
    T += [t for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") in ("qlognehvi", "snapped")]
def full(t):
    v, c = nd.part_values(t, ALL, 0, "outer")
    for key, pre in (("J", "Jw"), ("J_unw", "J")):
        v[key] = float(np.mean([np.mean([t["plots"][f"{pre}_outer_{i}_{y}"] for y in (2022, 2025)]) for i in range(5)]))
    return v, c
P = ('k','shrink','cut','old_km','agg_t','adj_km')
fmt = lambda v: " ".join(f"{o} {v[o]:.3f}" for o in nd.OBJ + ["d_good", "d_bad"])
cand = []
for t in T:
    if "error" in t: continue
    v, c = full(t)
    if nd.ok_cons(c) and v["auc_inv"] >= 0.75 and v["auc_tr"] >= 0.91: cand.append((v, t))
    if t.get("source") == "deployed": print("deployed", fmt(v))
print(len(T), "configs,", len(cand), "feasible on all data")
best = max(v["auc_inv"] for v, _ in cand)
near = sorted([(v, t) for v, t in cand],
              key=lambda x: (x[0]["d_mean"] if np.isfinite(x[0]["d_mean"]) else np.inf, x[1]["params"]["agg_t"], abs(x[1]["params"]["old_km"] - 3.0)))
for v, t in near:
    print(t.get("source")[:5], " ".join(f"{k}={t['params'][k]:.3g}" for k in P), "|", fmt(v))
json.dump([{"src": t.get("source"), "params": t["params"], "snapped": nd.snap(t["params"]), "vals": {o: float(v[o]) for o in nd.OBJ + ["d_mean"]}} for v, t in near], open(sys.argv[1], "w"), indent=1); raise SystemExit
json.dump({"unsnapped": near[0][1]["params"], "snapped": pk}, open(sys.argv[1], "w"))
print("pick ->", json.dumps(pk))
