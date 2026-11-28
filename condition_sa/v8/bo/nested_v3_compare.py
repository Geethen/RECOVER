"""Comparison after runs/nested_v3 (2026-11-21), every setting re-scored with nested_eval_v3.py (2022, 30
bioregions, minimum sizes 35): pooled OUTER values (J, transformed, invaded, adjacent AUC, decisive share) of
(a) the nested_v3 picks (primary decisive-share rule, secondary distance rule), (b) the nested_dec picks,
(c) the nested_crit1 picks, (d) the deployed setting (k 35, mean, embedding neighbours), and all-data values of
the all-data picks. Earlier settings keep their combination exactly: agg_t t -> p = 1 - 51 (1 - t), agg_t 0 ->
the minimum (p sentinel -1e9); geo_s = 1 (embedding neighbours). Pooled outer: each bioregion scored with the
setting of the fold that held it out (median over 30), J = mean over the 5 outer plot-fold pairs (2022).
Output: runs/nested_v3/compare.json. Run: pixi run --as-is python v8/bo/nested_v3_compare.py"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_v3 as n3  # noqa: E402
RUN = HERE / "runs" / "nested_v3"
sp = json.loads(n3.SPLIT.read_text())
P7 = ("k", "shrink", "cut", "old_km", "p", "adj_km", "geo_s")
COLS = {"auc_tr": "auc_tr", "auc_inv": "auc_inv_w", "auc_adj": "auc_adj", "dec": "dec", "dec_nat": "dec_nat",
        "dec_old": "dec_old", "half_med": "half_med"}
def conv(p):
    q = dict(p)
    if "agg_t" in q:
        t = q.pop("agg_t")
        q["p"] = -1e9 if t <= 0 else 1.0 - 51.0 * (1.0 - t)
    q.setdefault("geo_s", 1.0)
    return {k: q[k] for k in P7}
C = n3.Ctx()
cache = {}
def ev(p):
    key = json.dumps(p, sort_keys=True)
    if key not in cache:
        cache[key] = n3.evaluate(p | {"thr": False, "no_inv_ref": True}, C)
    return cache[key]
def pooled(results):
    rows, J = [], []
    for i, r in enumerate(results):
        rows += [x for x in r["regions"] if x["bioregion"] in sp["bioregion_groups"][i]]
        J.append(r["plots"][f"Jw_outer_{i}_2022"])
    o = {"J": float(np.mean(J))}
    for n, c in COLS.items():
        o[n] = float(np.median([x[c] for x in rows if x.get(c) is not None]))
    o["nat_scored_min"] = float(min(x["nat_scored"] for x in rows if x["reportable"]))
    return o
def alldata(r):
    o = {"J": float(np.mean([r["plots"][f"Jw_outer_{i}_2022"] for i in range(5)]))}
    for n, c in COLS.items():
        o[n] = float(np.median([x[c] for x in r["regions"] if x.get(c) is not None]))
    o["nat_scored_min"] = float(min(x["nat_scored"] for x in r["regions"] if x["reportable"]))
    o["plots_scored"] = r["plots"]["plots_scored_2022"]
    return o
out = {"pooled_outer": {}, "all_data": {}, "picks": {}}
rep_v3 = json.loads((RUN / "report.json").read_text())
for name, rep, key in (("nested_v3", rep_v3, "nested"), ("nested_v3_distrule", rep_v3, "nested_distrule"),
                       ("nested_dec", json.loads((HERE / "runs" / "nested_dec" / "report.json").read_text()), "nested"),
                       ("nested_crit1", json.loads((HERE / "runs" / "nested_crit1" / "report.json").read_text()), "nested")):
    ps = [conv(f[key]["params"]) for f in rep["folds"]]
    out["picks"][name] = ps
    out["pooled_outer"][name] = pooled([ev(p) for p in ps])
    print(name, {k: round(v, 3) for k, v in out["pooled_outer"][name].items()}, flush=True)
DEP = conv({"k": 35, "shrink": 0.525, "cut": 0.05, "old_km": 3.0, "agg_t": 1.0, "adj_km": 8.25})
r = ev(DEP)
out["pooled_outer"]["deployed_k35"] = pooled([r] * 5)
out["all_data"]["deployed_k35"] = alldata(r)
print("deployed_k35", {k: round(v, 3) for k, v in out["all_data"]["deployed_k35"].items()}, flush=True)
fp = json.loads((RUN / "final_pick.json").read_text())
for name, p in (("alldata_v3_dec", fp["dec"]["snapped"]), ("alldata_v3_dist", fp["dist"]["snapped"]),
                ("alldata_dec", json.loads((HERE / "runs" / "nested_dec" / "final_pick.json").read_text())["inv"]["snapped"]),
                ("alldata_crit1", json.loads((HERE / "runs" / "nested_crit1" / "final_pick.json").read_text())["snapped"])):
    p = conv(p)
    out["picks"][name] = p
    out["all_data"][name] = alldata(ev(p))
    print(name, p, {k: round(v, 3) for k, v in out["all_data"][name].items()}, flush=True)
(RUN / "compare.json").write_text(json.dumps(out, indent=1, default=float))
