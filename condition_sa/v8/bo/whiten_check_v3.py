"""S3 whitening check at the deployed setting v3_k25 (2026-11-23): shrink 0.625 (deployed) against 1.0 (no
whitening: plain cosine on centred unit embeddings) and 0.2, v3 evaluator on all data (2022, 30 bioregions,
pools >= 35); as agg_check_v3.py. Also the number of bioregions where each measure is lower than deployed.
Output: runs/nested_v3/whiten_check_v3.json. Run (from condition_sa): pixi run --as-is python v8/bo/whiten_check_v3.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import nested_eval_v3 as n3  # noqa: E402
DEP = {"k": 25, "shrink": 0.625, "cut": 0.05, "old_km": 2.0, "adj_km": 28.5, "geo_s": 1.0, "p": -10.0, "thr": False, "no_inv_ref": True}
COLS = {"auc_crop": "auc_crop", "auc_tr": "auc_tr", "auc_inv": "auc_inv_w", "auc_adj": "auc_adj", "dec": "dec"}
C = n3.Ctx()
out, per = {}, {}
for s in (0.625, 1.0, 0.2):
    r = n3.evaluate(DEP | {"shrink": s}, C)
    o = {"J": float(np.mean([r["plots"][f"Jw_outer_{i}_2022"] for i in range(5)]))}
    per[s] = {n: {x["bioregion"]: x[c] for x in r["regions"] if x.get(c) is not None} for n, c in COLS.items()}
    for n in COLS:
        o[n] = float(np.median(list(per[s][n].values())))
    out[str(s)] = o
    print(s, {k: round(v, 3) for k, v in o.items()}, flush=True)
for s in (1.0, 0.2):
    out[str(s)]["n_lower_than_deployed"] = {n: [int(sum(per[s][n][b] < per[0.625][n][b] for b in per[s][n] if b in per[0.625][n])),
                                                len([b for b in per[s][n] if b in per[0.625][n]])] for n in COLS}
(Path(__file__).resolve().parent / "runs" / "nested_v3" / "whiten_check_v3.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
