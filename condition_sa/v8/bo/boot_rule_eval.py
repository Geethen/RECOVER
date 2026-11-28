"""Outer values of the bootstrap-rule picks (boot_picks.json) and a one-at-a-time k profile at the full-data pick.
Run: pixi run --as-is python v8/bo/boot_rule_eval.py  -> runs/nested_inv/boot_eval.json"""
import json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import nested_eval_fast as nf  # noqa: E402

OUT = HERE / "runs" / "nested_inv"
sp = json.loads((HERE / "nested_split.json").read_text())
P = ("k", "shrink", "cut", "old_km", "agg_t", "adj_km")


def part(res, regions, i, partname):
    R = [r for r in res["regions"] if r["bioregion"] in regions]
    med = lambda c: float(np.median([r[c] for r in R if r.get(c) is not None]))  # noqa: E731
    pj = res["plots"]
    return {"J": float(np.mean([pj[f"Jw_{partname}_{i}_{y}"] for y in (2022, 2025)])), "auc_tr": med("auc_tr"),
            "auc_inv": med("auc_inv_w"), "auc_adj": med("auc_adj"), "d_good": med("d_good_km")}


C = nf.Ctx()
cache = {}
def ev(p):
    key = json.dumps({k: p[k] for k in P}, sort_keys=True)
    if key not in cache:
        cache[key] = nf.evaluate({k: p[k] for k in P} | {"thr": False, "no_inv_ref": True}, C)
    return cache[key]


picks = json.loads((OUT / "boot_picks.json").read_text())
out = {"rules": {}, "k_profile": {}}
for rule in ("largest_k", "best_J", "min_d"):
    folds = []
    for i in range(5):
        p = picks[f"fold{i}"][rule]
        folds.append({"params": p, **part(ev(p), set(sp["bioregion_groups"][i]), i, "outer")})
    regs = [x for i in range(5) for x in ev(picks[f"fold{i}"][rule])["regions"] if x["bioregion"] in sp["bioregion_groups"][i]]
    medr = lambda c: float(np.median([x[c] for x in regs if x.get(c) is not None]))  # noqa: E731
    pooled = {"J": float(np.mean([f["J"] for f in folds])), "auc_tr": medr("auc_tr"), "auc_inv": medr("auc_inv_w"),
              "auc_adj": medr("auc_adj")}   # as report(): J mean of folds, AUCs median over the 31 outer bioregions
    out["rules"][rule] = {"pooled_outer": pooled, "folds": folds}
    print(rule, {o: round(v, 3) for o, v in pooled.items()}, "k", [f["params"]["k"] for f in folds], flush=True)

base = json.loads((OUT / "final_pick.json").read_text())["snapped"]
ALL = set(b for g in sp["bioregion_groups"] for b in g)
prof = {}
for k in (5, 8, 11, 14, 17, 25, 35, 50):
    r = ev({**base, "k": k})
    R = r["regions"]; pj = r["plots"]
    prof[k] = {"M": float(np.mean([pj[f"Jw_outer_{i}_{y}"] for i in range(5) for y in (2022, 2025)])),
               "inv": {x["bioregion"]: x["auc_inv_w"] for x in R if x.get("auc_inv_w") is not None},
               "tr": {x["bioregion"]: x["auc_tr"] for x in R if x.get("auc_tr") is not None}}
rng = np.random.default_rng(3)
for k, v in prof.items():
    row = {"M": v["M"]}
    for c in ("inv", "tr"):
        b = list(prof[5][c])
        d = np.array([v[c][x] - prof[5][c][x] for x in b if x in v[c]])
        bm = np.median(d[rng.integers(0, len(d), (2000, len(d)))], 1)
        row[c] = float(np.median(list(v[c].values())))
        row[f"{c}_vs_k5"] = [float(np.median(d)), float(np.quantile(bm, .025)), float(np.quantile(bm, .975))]
    out["k_profile"][k] = row
    print("k", k, {a: (round(b, 3) if isinstance(b, float) else [round(x, 3) for x in b]) for a, b in row.items()}, flush=True)
(OUT / "boot_eval.json").write_text(json.dumps(out, indent=1, default=float))
