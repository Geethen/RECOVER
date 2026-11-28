"""Before the nested_dec run (2026-11-21): noise of the decisive share across bootstrap seeds at the deployed
setting (k 35, shrink .525, cut .05, old 3 km, mean, adjacent 8.25 km), its k profile at that setting, and the
pre-optimisation setting's inner values per outer fold (for the floor). Output: runs/nested_dec_pre/noise.json.
Run: pixi run --as-is python v8/bo/dec_noise_check.py"""
import json, sys, time
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_dec as nd, nested_eval_fast as nf  # noqa: E401,E402
sp = json.loads((HERE / "nested_split.json").read_text())
OUTD = HERE / "runs" / "nested_dec_pre"; OUTD.mkdir(parents=True, exist_ok=True)
DEP = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25, "thr": False, "no_inv_ref": True}
PRE = {"k": 25, "shrink": 0.2, "cut": 0.02, "old_km": 3.0, "agg_t": 0.0, "adj_km": 10.0, "thr": False, "no_inv_ref": True}
C = nf.Ctx()
def summ(r):
    R = r["regions"]
    med = lambda c, regs=None: float(np.median([x[c] for x in R if x.get(c) is not None and (regs is None or x["bioregion"] in regs)]))
    inner = [med("dec", {b for j, g in enumerate(sp["bioregion_groups"]) if j != i for b in g}) for i in range(5)]
    return {"dec": med("dec"), "dec_nat": med("dec_nat"), "dec_old": med("dec_old"), "half": med("half_med"),
            "inner": inner, "per_bio": {x["bioregion"]: x.get("dec") for x in R}}
out = {"seeds": {}, "k": {}, "pre": None}
for s in range(5):
    t = time.time(); r = nd.evaluate(DEP | {"dec_seed": s}, C); out["seeds"][s] = summ(r)
    print("seed", s, round(time.time() - t), {k: (round(v, 4) if isinstance(v, float) else [round(x, 4) for x in v]) for k, v in out["seeds"][s].items() if k != "per_bio"}, flush=True)
out["pre"] = summ(nd.evaluate(PRE, C)); print("pre", {k: v for k, v in out["pre"].items() if k != "per_bio"}, flush=True)
for k in (5, 10, 17, 25, 50, 75, 100):
    out["k"][k] = summ(nd.evaluate(DEP | {"k": k}, C))
    print("k", k, {kk: v for kk, v in out["k"][k].items() if kk != "per_bio"}, flush=True)
(OUTD / "noise.json").write_text(json.dumps(out, indent=1))
