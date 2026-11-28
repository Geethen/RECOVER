"""Manuscript 3.6 numbers after the criterion-1 fix + skip 76 (2026-11-17): per-bioregion out-of-fold AUCs of the
deployed setting (adjacent, invaded, cropland), reported bioregions only (deploy.SKIP)."""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import nested_eval_fast as nf  # noqa: E402
import deploy  # noqa: E402
dep = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25}
r = nf.evaluate(dep | {"thr": False, "no_inv_ref": True}, nf.Ctx())
R = [x for x in r["regions"] if int(x.get("region", x.get("bioregion", -1))) not in deploy.SKIP]
out = {"n_regions": len(R), "keys": sorted(R[0].keys())}
for c in ("auc_tr", "auc_crop", "auc_inv_w", "auc_inv", "auc_adj"):
    v = [x[c] for x in R if x.get(c) is not None and np.isfinite(x[c])]
    if v:
        out[c] = {"median": float(np.median(v)), "n": len(v)}
out["regions"] = R
(HERE / "runs" / "nested_crit1" / "eval_numbers.json").write_text(json.dumps(out, indent=1, default=float))
print({k: v for k, v in out.items() if k != "regions"})
