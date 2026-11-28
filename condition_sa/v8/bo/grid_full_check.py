"""Grid-point check (user, 2026-11-15): the deployed setting (final pick snapped, k = 35) evaluated with the 240 m
grid points as built (SANLC only) and with V8_GRID_FULL=1 (grid points failing criteria 1-3 are no longer good).
Run once per setting: V8_GRID_FULL=0|1 pixi run --as-is python v8/bo/grid_full_check.py -> runs/methods_checks/grid_full_<0|1>.json"""
import json, os, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
P = ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")
base = {**json.loads((HERE / "runs" / "nested_inv" / "final_pick.json").read_text())["snapped"], "k": 35}
r = nf.evaluate({k: base[k] for k in P} | {"thr": False, "no_inv_ref": True}, nf.Ctx())
pj = r["plots"]
out = {"grid_full": os.environ.get("V8_GRID_FULL") == "1",
       "M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)])),
       "regions": r["regions"]}
for c in ("auc_tr", "auc_inv_w", "auc_adj", "auc_crop"):
    out["median_" + c] = float(np.median([x[c] for x in r["regions"] if x.get(c) is not None]))
f = HERE / "runs" / "methods_checks" / f"grid_full_{int(out['grid_full'])}.json"
f.write_text(json.dumps(out, indent=1, default=float))
print({k: v for k, v in out.items() if k != "regions"})
