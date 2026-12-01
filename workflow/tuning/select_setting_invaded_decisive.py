"""Nested estimate of a selection rule that weighs invaded AUC and decisive share equally.

Settings are ranked on invaded AUC and decisive share with equal weight (each scaled by its range over the feasible
settings, then summed). For each outer fold i of the nested search, the rule is applied to the INNER values of every
feasible trial (shared design + that fold's qLogNEHVI trials; floors and coverage as nested_search.select); the top
setting's OUTER values are pooled over the 5 folds (median over the 30 held-out bioregions; J = mean of the 5 outer
plot-fold pairs). Values come from the stored trials (unsnapped). Also reports the rank of the deployed setting
(DEP below) inside each fold, as a check that it is among the best on this rule too.
Inputs: workflow/tuning/runs/nested_v3/shared.jsonl and fold<i>.jsonl (nested_search.py).
Outputs: workflow/tuning/runs/nested_v3/invdec_rule.json.
Run: cd workflow/tuning/optenv && pixi run python ../select_setting_invaded_decisive.py
"""
import sys, json
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parent))
import numpy as np
import nested_search as nd
sp = nd.split()
S = nd.load(nd.OUT / "shared.jsonl")
DEP = dict(k=25, shrink=0.6214, old_km=1.9509)
out = {"folds": [], "rule": "max of (inv - min)/range + (dec - min)/range over feasible inner settings"}
rows, J = [], []
for i in range(5):
    A = [t for t in nd.load(nd.OUT / f"fold{i}.jsonl") if t.get("source") == "qlognehvi"]
    cand = []
    for t in S + A:
        if "error" in t:
            continue
        v, c = nd.inner_of(t, i, sp)
        if nd.ok_cons(c) and nd.meets_floors(v):
            cand.append((v, t))
    inv = np.array([v["auc_inv"] for v, _ in cand]); dec = np.array([v["dec"] for v, _ in cand])
    s = (inv - inv.min()) / np.ptp(inv) + (dec - dec.min()) / np.ptp(dec)
    o = np.argsort(-s)
    v, t = cand[o[0]]
    ov, _ = nd.outer_of(t, i, sp)
    dep_rank = next((int(r) + 1 for r, j in enumerate(o) if all(abs(cand[j][1]["params"][k] - x) < 1e-3 for k, x in DEP.items())), None)
    out["folds"].append({"fold": i, "n_feasible": len(cand), "params": t["params"], "inner": v, "outer": ov,
                         "deployed_rank_inner": dep_rank})
    rows += [r for r in t["regions"] if r["bioregion"] in sp["bioregion_groups"][i]]
    J.append(t["plots"][f"Jw_outer_{i}_2022"])
    print(i, {k: t["params"][k] for k in ("k", "shrink", "cut", "old_km", "p", "adj_km", "geo_s")},
          "inner inv %.3f dec %.3f | outer inv %.3f dec %.3f | deployed rank %s of %d"
          % (v["auc_inv"], v["dec"], ov["auc_inv"], ov["dec"], dep_rank, len(cand)), flush=True)
med = lambda c: float(np.median([r[c] for r in rows if r.get(c) is not None]))  # noqa: E731
out["pooled_outer"] = {"J": float(np.mean(J)), "auc_tr": med("auc_tr"), "auc_inv": med("auc_inv_w"),
                       "auc_adj": med("auc_adj"), "dec": med("dec"), "auc_crop": med("auc_crop"),
                       "n_inv": sum(r.get("auc_inv_w") is not None for r in rows)}
out["per_bioregion"] = rows
print("pooled outer", {k: round(v, 3) for k, v in out["pooled_outer"].items()})
(nd.OUT / "invdec_rule.json").write_text(json.dumps(out, indent=1, default=float))
