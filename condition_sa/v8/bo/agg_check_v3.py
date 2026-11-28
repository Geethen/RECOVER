"""S8 combination check at the deployed setting v3_k25 (2026-11-22): the same setting scored with the arithmetic
mean (p 1), geometric (p 0), harmonic (p -1), the deployed power mean (p -10) and the minimum, with the v3
evaluator on all data (2022, 30 bioregions, pools >= 35). Output: runs/nested_v3/agg_check_v3.json
Run (from condition_sa): pixi run --as-is python v8/bo/agg_check_v3.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nested_eval_v3 as n3  # noqa: E402
DEP = {"k": 25, "shrink": 0.625, "cut": 0.05, "old_km": 2.0, "adj_km": 28.5, "geo_s": 1.0, "thr": False, "no_inv_ref": True}
COLS = {"auc_crop": "auc_crop", "auc_tr": "auc_tr", "auc_inv": "auc_inv_w", "auc_adj": "auc_adj", "dec": "dec"}
C = n3.Ctx()
out = {}
for name, p in (("mean", 1.0), ("geometric", 0.0), ("harmonic", -1.0), ("power_-10", -10.0), ("minimum", -1e9)):
    r = n3.evaluate(DEP | {"p": p}, C)
    o = {"J": float(np.mean([r["plots"][f"Jw_outer_{i}_2022"] for i in range(5)]))}
    for n, c in COLS.items():
        o[n] = float(np.median([x[c] for x in r["regions"] if x.get(c) is not None]))
    o["n_inv"] = sum(x.get("auc_inv_w") is not None for x in r["regions"])
    out[name] = o
    print(name, {k: round(v, 3) for k, v in o.items()}, flush=True)
(Path(__file__).resolve().parent / "runs" / "nested_v3" / "agg_check_v3.json").write_text(json.dumps(out, indent=1))
