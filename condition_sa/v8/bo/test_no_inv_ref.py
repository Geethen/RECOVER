"""Check of the no_inv_ref flag (2026-11-10): flag off = runs/nested_final/final_snapped.json exactly; flag on =
check_followups.py's "any" filter (d_old marked) at 4 km and 0 km."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf
import check_followups as cf
C = nf.Ctx()
ref = json.loads((HERE / "runs" / "nested_final" / "final_snapped.json").read_text())
P = {k: ref["params"][k] for k in ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")} | {"thr": False}
off = nf.evaluate(P, C)
d = max(abs((a["auc_tr"] or 0) - (b["auc_tr"] or 0)) + abs((a["auc_inv_w"] or 0) - (b["auc_inv_w"] or 0))
        for a, b in zip(off["regions"], ref["regions"]))
print("flag off vs final_snapped: max diff", d, "J", off["plots"]["Jw_outer_0_2022"] - ref["plots"]["Jw_outer_0_2022"])
fu = json.loads((HERE / "runs" / "check_followups.json").read_text())["invaded_in_reference"]
for o in (4.0, 0.0):
    on = cf.summary(nf.evaluate({**P, "old_km": o, "no_inv_ref": True}, C))
    old = fu[f"any_{o}"]
    print(o, {k: (round(on[k], 6), round(old[k], 6)) for k in ("M", "auc_tr", "auc_inv", "n_stable_min")})
