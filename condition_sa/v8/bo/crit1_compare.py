"""After the criterion-1 fix (2026-11-16): all-data values of the deployed setting vs the new full-data pick."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
P = ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")
dep = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25}
new = {k: v for k, v in json.loads((HERE / "runs" / "nested_crit1" / "final_pick.json").read_text())["snapped"].items() if k in P}
C = nf.Ctx()
out = {}
for name, p in (("deployed_k35", dep), ("deployed_k5", dep | {"k": 5}), ("new_pick", new), ("new_pick_k35", new | {"k": 35}),
                ("new_pick_old3", new | {"old_km": 3.0}), ("new_pick_old3_k35", new | {"old_km": 3.0, "k": 35})):
    r = nf.evaluate(p | {"thr": False, "no_inv_ref": True}, C)
    pj = r["plots"]
    o = {"params": p, "M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)]))}
    for c in ("auc_tr", "auc_inv_w", "auc_adj"):
        o[c] = float(np.median([x[c] for x in r["regions"] if x.get(c) is not None]))
    o["n_regions"] = len(r["regions"])
    out[name] = o
    print(name, {k: (round(v, 3) if isinstance(v, float) else v) for k, v in o.items() if k != "params"}, flush=True)
(HERE / "runs" / "nested_crit1" / "compare_all_data.json").write_text(json.dumps(out, indent=1))
