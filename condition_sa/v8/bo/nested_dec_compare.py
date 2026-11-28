"""Comparison after runs/nested_dec (2026-11-21): pooled OUTER values (J, transformed, invaded, adjacent AUC,
decisive share) of (a) the nested_dec picks (primary rule and decisive rule; from runs/nested_dec/report.json),
(b) the nested_crit1 picks (re-scored with nested_eval_dec.py, which reproduces the four old values exactly),
(c) the deployed setting (k 35) and its k profile, and all-data values of the all-data picks.
Pooled outer as the driver's report: each bioregion scored with the setting of the fold that held it out
(median over the 31 bioregions), J = mean over the 5 outer plot-fold pairs.
Output: runs/nested_dec/compare.json. Run: pixi run --as-is python v8/bo/nested_dec_compare.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_dec as nde, nested_eval_fast as nf  # noqa: E401,E402
RUN = HERE / "runs" / "nested_dec"
sp = json.loads((HERE / "nested_split.json").read_text())
P6 = ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")
DEP = {"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25}
COLS = {"auc_tr": "auc_tr", "auc_inv": "auc_inv_w", "auc_adj": "auc_adj", "dec": "dec", "dec_nat": "dec_nat",
        "dec_old": "dec_old", "half_med": "half_med"}
C = nf.Ctx()
cache = {}
def ev(p):
    key = json.dumps({k: p[k] for k in P6}, sort_keys=True)
    if key not in cache:
        cache[key] = nde.evaluate({k: p[k] for k in P6} | {"thr": False, "no_inv_ref": True}, C)
    return cache[key]
def pooled(results):
    """results[i] = evaluation used for outer fold i."""
    rows, J = [], []
    for i, r in enumerate(results):
        rows += [x for x in r["regions"] if x["bioregion"] in sp["bioregion_groups"][i]]
        J.append(np.mean([r["plots"][f"Jw_outer_{i}_{y}"] for y in (2022, 2025)]))
    o = {"J": float(np.mean(J))}
    for n, c in COLS.items():
        o[n] = float(np.median([x[c] for x in rows if x.get(c) is not None]))
    return o
def alldata(r):
    o = {"J": float(np.mean([r["plots"][f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)]))}
    for n, c in COLS.items():
        o[n] = float(np.median([x[c] for x in r["regions"] if x.get(c) is not None]))
    return o
out = {"pooled_outer": {}, "all_data": {}, "picks": {}}
rep_dec = json.loads((RUN / "report.json").read_text())
rep_c1 = json.loads((HERE / "runs" / "nested_crit1" / "report.json").read_text())
for name, rep, key in (("nested_dec", rep_dec, "nested"), ("nested_dec_decrule", rep_dec, "nested_decrule"),
                       ("nested_crit1", rep_c1, "nested")):
    ps = [f[key]["params"] for f in rep["folds"]]
    out["picks"][name] = [{k: p[k] for k in P6} for p in ps]
    out["pooled_outer"][name] = pooled([ev(p) for p in ps])
    print(name, {k: round(v, 3) for k, v in out["pooled_outer"][name].items()}, flush=True)
for k in (5, 10, 17, 25, 35, 50, 75):
    r = ev(DEP | {"k": k})
    out["pooled_outer"][f"deployed_k{k}"] = pooled([r] * 5)
    out["all_data"][f"deployed_k{k}"] = alldata(r)
    print(f"deployed k{k}", {kk: round(v, 3) for kk, v in out["pooled_outer"][f"deployed_k{k}"].items()}, flush=True)
fp = json.loads((RUN / "final_pick.json").read_text())
c1 = json.loads((HERE / "runs" / "nested_crit1" / "final_pick.json").read_text())["snapped"]
for name, p in (("alldata_dec_inv", fp["inv"]["snapped"]), ("alldata_dec_dec", fp["dec"]["snapped"]), ("alldata_crit1", c1)):
    out["picks"][name] = {k: p[k] for k in P6}
    out["all_data"][name] = alldata(ev(p))
    print(name, out["picks"][name], {k: round(v, 3) for k, v in out["all_data"][name].items()}, flush=True)
(RUN / "compare.json").write_text(json.dumps(out, indent=1, default=float))
