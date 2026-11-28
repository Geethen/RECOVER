"""All-data selection for runs/nested_dec (pre-stated in nested_driver_dec.py): both rules applied to every
configuration of the run on all 31 bioregions (J = mean of the 5 outer plot-fold-pair weighted J values, which
together cover all 10 plot folds), as nested_inv_pick.py. Output: runs/nested_dec/final_pick.json.
Run (optenv): pixi run python ../nested_dec_pick.py"""
import sys, json
sys.path.insert(0, r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8\bo")
import numpy as np
import nested_driver_dec as nd
sp = nd.split(); ALL = set(b for g in sp["bioregion_groups"] for b in g)
T = nd.load(nd.OUT / "shared.jsonl")
for i in range(5):
    T += [t for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") in ("qlognehvi", "snapped", "snapped_dec")]
def full(t):
    v, c = nd.part_values(t, ALL, 0, "outer")
    for key, pre in (("J", "Jw"), ("J_unw", "J")):
        v[key] = float(np.mean([np.mean([t["plots"][f"{pre}_outer_{i}_{y}"] for y in (2022, 2025)]) for i in range(5)]))
    return v, c
P = ('k', 'shrink', 'cut', 'old_km', 'agg_t', 'adj_km')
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
for rule, key in (("inv", lambda x: (dk(x[0]), x[1]["params"]["agg_t"], abs(x[1]["params"]["old_km"] - 3.0))),
                  ("dec", lambda x: (-round(x[0]["dec"], 3), dk(x[0]), x[1]["params"]["agg_t"], abs(x[1]["params"]["old_km"] - 3.0)))):
    ns = sorted(near, key=key)
    print(f"rule {rule}:")
    for v, t in ns:
        print(" ", t.get("source")[:6], " ".join(f"{k}={t['params'][k]:.3g}" for k in P), "|", fmt(v))
    out[rule] = {"unsnapped": ns[0][1]["params"], "snapped": nd.snap(ns[0][1]["params"]), "all_data": ns[0][0]}
    print(" pick ->", json.dumps(out[rule]["snapped"]))
(nd.OUT / "final_pick.json").write_text(json.dumps(out, indent=1, default=float))
