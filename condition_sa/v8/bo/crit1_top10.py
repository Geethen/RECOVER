"""Top 10 feasible configurations of runs/nested_crit1 by all-data invaded AUC (user, 2026-11-16)."""
import sys, json
sys.path.insert(0, r"C:\Users\geethen.singh\projects\postdoc2\code\condition_sa\v8\bo")
import numpy as np
import nested_driver_inv as nd
exec(open(nd.Path(__file__).resolve().parent / "nested_inv_pick.py").read().split("best = max")[0].split("P = ('k'")[0])
P = ('k','shrink','cut','old_km','agg_t','adj_km')
cand = []
for t in T:
    if "error" in t: continue
    v, c = full(t)
    if nd.ok_cons(c) and nd.meets_floors(v): cand.append((v, t))
cand.sort(key=lambda x: -x[0]["auc_inv"])
rows = [{**{k: t["params"][k] for k in P}, "source": t.get("source"), **{o: v[o] for o in nd.OBJ + ["d_good", "d_bad", "d_mean"]}} for v, t in cand[:10]]
json.dump(rows, open(nd.OUT / "top10_inv.json", "w"), indent=1, default=float)
print(f"{len(cand)} feasible of {len(T)}")
print(f"{'#':>2} {'k':>3} {'shrink':>6} {'cut':>5} {'old_km':>6} {'agg_t':>5} {'adj_km':>6} | {'J':>5} {'tr':>5} {'inv':>5} {'adj':>5} {'d_good':>6} {'d_bad':>6}")
for i, r in enumerate(rows, 1):
    print(f"{i:>2} {r['k']:>3.0f} {r['shrink']:>6.3f} {r['cut']:>5.3f} {r['old_km']:>6.2f} {r['agg_t']:>5.2f} {r['adj_km']:>6.2f} | "
          f"{r['J']:.3f} {r['auc_tr']:.3f} {r['auc_inv']:.3f} {r['auc_adj']:.3f} {r['d_good']:>6.1f} {r['d_bad']:>6.1f}")
