"""[2026-11-17 copy: rerun after the criterion-1 fix, output to runs/nested_crit1] Whitening check (user comment 15 Nov: 'whitening is not common with embeddings'): the deployed settings
(final pick, k = 35) with shrink 0.525 (deployed) against shrink 1.0 (= no whitening: covariance replaced by a
scaled identity, i.e. plain cosine on centred unit embeddings) and 0.2. All-data values as top_defensibility /
boot_rule_eval (training-plot M = mean of the outer-fold weighted M; AUCs median over bioregions; paired
bioregion differences vs deployed with a bootstrap 95% interval).
Run: pixi run --as-is python v8/bo/whiten_check.py -> runs/nested_inv/whiten_check.json"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402
OUT = HERE / "runs" / "nested_inv"
P = ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")
base = {**json.loads((OUT / "final_pick.json").read_text())["snapped"], "k": 35}
C = nf.Ctx()
res = {}
for s in (0.525, 1.0, 0.2):
    r = nf.evaluate({k: base[k] for k in P} | {"shrink": s, "thr": False, "no_inv_ref": True}, C)
    pj = r["plots"]
    res[s] = {"M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)])),
              **{c: {x["bioregion"]: x[c] for x in r["regions"] if x.get(c) is not None}
                 for c in ("auc_tr", "auc_inv_w", "auc_adj", "auc_crop")}}
    print(s, round(res[s]["M"], 3), {c: round(float(np.median(list(res[s][c].values()))), 3)
                                    for c in ("auc_tr", "auc_inv_w", "auc_adj", "auc_crop")}, flush=True)
rng = np.random.default_rng(3)
out = {"base": base, "rows": {}}
for s, v in res.items():
    row = {"M": v["M"]}
    for c in ("auc_tr", "auc_inv_w", "auc_adj", "auc_crop"):
        b = [x for x in res[0.525][c] if x in v[c]]
        d = np.array([v[c][x] - res[0.525][c][x] for x in b])
        bm = np.median(d[rng.integers(0, len(d), (2000, len(d)))], 1)
        row[c] = float(np.median(list(v[c].values())))
        row[c + "_vs_deployed"] = [float(np.median(d)), float(np.quantile(bm, .025)), float(np.quantile(bm, .975)), int((d > 0).sum()), int((d < 0).sum())]
    out["rows"][str(s)] = row
(HERE / "runs" / "nested_crit1" / "whiten_check.json").write_text(json.dumps(out, indent=1, default=float))
print(json.dumps(out["rows"], indent=1, default=float))
