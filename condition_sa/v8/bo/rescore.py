"""Re-score a finished run after an objective definition changed, without re-running the evaluator.

stage2 (2026-11-09): neg_contam = -|info.contam_mean| (was -contam_mean). The original log is kept as
trials_before_rescore.jsonl; feasibility, scaled values, Pareto flags and the hypervolume are recomputed.
Run (optenv): pixi run python ../rescore.py stage2
"""
import json
import shutil
import sys

import numpy as np

import bo_driver as bd

stage = sys.argv[1]
cfg = bd.STAGES[stage]
out = bd.BO / "runs" / stage
log = out / "trials.jsonl"
bak = out / "trials_before_rescore.jsonl"
if not bak.exists():
    shutil.copy(log, bak)
T = [json.loads(x) for x in bak.read_text().splitlines() if x.strip()]
for t in T:
    if stage == "stage2" and "objectives" in t:
        t["objectives"]["neg_contam"] = -abs(t["info"]["contam_mean"])
base = T[0]
for i, t in enumerate(T):
    t["feasible"] = bd.feasible(cfg, t, base)
    t["scaled"] = bd.scaled(cfg, t, base["objectives"]) if t["feasible"] else None
    F = [x for x in T[:i + 1] if x["feasible"]]
    hv, nd = bd.hv_and_front(np.array([x["scaled"] for x in F]))
    for x, f in zip(F, nd):
        x["pareto"] = bool(f)
    t["hv"] = hv
log.write_text("".join(json.dumps(t, default=float) + "\n" for t in T))
(out / "front.json").write_text(json.dumps([t["trial"] for t in T if t["feasible"] and t.get("pareto")]))
print(f"{len(T)} trials re-scored; HV {T[-1]['hv']:.3f}")
