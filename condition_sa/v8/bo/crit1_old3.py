import sys, json
sys.path.insert(0, r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8\bo")
import numpy as np
import nested_driver_inv as nd
exec(open(nd.Path(__file__).resolve().parent / "nested_inv_pick.py").read().split("best = max")[0].split("P = ('k'")[0])
cand = []
for t in T:
    if "error" in t: continue
    v, c = full(t)
    if nd.ok_cons(c) and nd.meets_floors(v): cand.append((v, t))
cand.sort(key=lambda x: -x[0]["auc_inv"])
for i, (v, t) in enumerate(cand, 1):
    p = t["params"]
    if p["old_km"] >= 2.75:
        print(i, {k: round(p[k], 3) for k in ('k','shrink','cut','old_km','agg_t','adj_km')}, {o: round(v[o], 3) for o in nd.OBJ}); break
