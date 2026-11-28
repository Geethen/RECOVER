"""Nested selection and report for the LOCAL-scope tuning (user, 2026-11-10). Rule fixed before any table existed.

Tables (local_nested_eval.py): fold<i> = outer fold i's bioregion-scope pick from runs/nested_final (honest
nesting: the bioregion settings of fold i never saw fold i's outer data); full = the deployed (full-data) pick.
Inner set of fold i = bioregions outside group i (nested_split.json) + plot part inner_i; outer = group i + outer_i.

Values of a configuration on a set: auc_tr = median over the set's bioregions of the TWCV-weighted transformed
AUC; auc_inv = median over those with a NIAPS term of the TWCV-weighted invaded AUC; J = mean over 2022 / 2025 of
the TWCV-weighted plot J of the part; d_ref = mean over the set's sampled old-field cells (PPS: plain mean = area
mean) of the mean distance to the near-natural and converted references used; local_share = share of those cells
with a local score; plots_scored, nat_scored_min.
Rule (per outer fold on its inner set; on all data for deployment):
  feasible = grid configuration (not "bio" / "legacy") with
     auc_tr  >= bio auc_tr  - 0.01,  auc_inv >= bio auc_inv - 0.01,  J >= bio J - 0.015   (same inner data),
     local_share >= 0.8, plots_scored >= 0.99, nat_scored_min >= 0.95;
  pick = smallest d_ref (rounded to 0.1 km), ties -> larger k_local, then larger r_max;
  no feasible configuration -> "bio" (the bioregion score only).
Report: per fold inner / outer values of pick, bio and legacy; pooled outer (each bioregion under its own fold's
pick: medians over the 31 bioregions, J mean over folds, d_ref / local share over all outer cells); paired outer
differences pick - bio and pick - legacy per bioregion with 95% bootstrap intervals of the median (2,000 draws).
Run: pixi run --as-is python v8/bo/local_nested_select.py   -> runs/local_nested/report.json, grid_inner.csv
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from local_nested_eval import OUT, KL_GRID, RMAX_GRID, CONFIGS, cfg_name  # noqa: E402

MARGIN = {"auc_tr": 0.01, "auc_inv": 0.01, "J": 0.015}
MIN_LOCAL, MIN_PLOTS, MIN_NAT = 0.8, 0.99, 0.95
GRID = [cfg_name(kl, rm) for kl in KL_GRID for rm in RMAX_GRID]
KEY = {cfg_name(kl, rm): (kl, 1e9 if rm is None else rm) for kl in KL_GRID for rm in RMAX_GRID}


def load(name):
    T = json.loads((OUT / f"table_{name}.json").read_text())
    return T, pd.read_parquet(OUT / f"cells_{name}.parquet")


def values(T, cells, regs, part):
    regs = set(regs)
    R = [r for r in T["regions"] if r["bioregion"] in regs]
    cl = cells[cells.bioregion_id.astype(int).isin(regs)]
    out = {}
    for c in CONFIGS:
        tr = [r["configs"][c]["auc_tr"] for r in R if r["configs"][c]["auc_tr"] is not None]
        inv = [r["configs"][c]["auc_inv_w"] for r in R if r["use_inv"] and r["configs"][c]["auc_inv_w"] is not None]
        pj = T["plots"][c]
        out[c] = {"auc_tr": float(np.median(tr)), "auc_inv": float(np.median(inv)),
                  "J": float(np.mean([pj[f"Jw_{part}_{y}"] for y in (2022, 2025)])),
                  "J_unw": float(np.mean([pj[f"J_{part}_{y}"] for y in (2022, 2025)])),
                  "d_ref": float(cl[f"d_{c}"].mean()), "local_share": float(cl[f"loc_{c}"].mean()),
                  "plots_scored": min(pj["plots_scored_2022"], pj["plots_scored_2025"]),
                  "plots_local": float(np.mean([pj["plots_local_2022"], pj["plots_local_2025"]])),
                  "nat_scored_min": min(r["configs"][c]["nat_scored"] for r in R),
                  "probe_local": float(np.nanmean([r["configs"][c]["probe_local"] for r in R]))}
    for kl in KL_GRID:
        r = cl[f"r_k{kl}"]
        out[f"ring_k{kl}"] = {"p50": float(r.median()), "p90": float(r.quantile(0.9)), "n_cells": int(len(r))}
    return out


def feasible(v, c):
    b = v["bio"]
    x = v[c]
    return (x["auc_tr"] >= b["auc_tr"] - MARGIN["auc_tr"] and x["auc_inv"] >= b["auc_inv"] - MARGIN["auc_inv"]
            and x["J"] >= b["J"] - MARGIN["J"] and x["local_share"] >= MIN_LOCAL
            and x["plots_scored"] >= MIN_PLOTS and x["nat_scored_min"] >= MIN_NAT)


def select(v):
    F = [c for c in GRID if feasible(v, c)]
    if not F:
        return "bio", F
    return min(F, key=lambda c: (round(v[c]["d_ref"], 1), -KEY[c][0], -KEY[c][1])), F


def boot_median(d, n=2000, seed=11):
    d = np.asarray([x for x in d if x is not None and np.isfinite(x)])
    if len(d) < 3:
        return None
    rng = np.random.default_rng(seed)
    m = np.median(d[rng.integers(0, len(d), (n, len(d)))], 1)
    return {"median": float(np.median(d)), "lo": float(np.quantile(m, 0.025)), "hi": float(np.quantile(m, 0.975)),
            "n": int(len(d)), "share_positive": float(np.mean(d > 0))}


def main():
    sp = json.loads((HERE / "nested_split.json").read_text())
    groups = sp["bioregion_groups"]
    rep = {"rule": {"margin": MARGIN, "min_local_share": MIN_LOCAL, "min_plots": MIN_PLOTS, "min_nat": MIN_NAT},
           "folds": [], "pooled_outer": {}, "paired_outer": {}}
    grid_rows = []
    per_b = {n: {} for n in ("pick", "bio", "legacy")}
    J = {n: [] for n in per_b}
    outer_cells = {n: [] for n in per_b}
    for i in range(5):
        T, cells = load(f"fold{i}")
        inner = [b for j, g in enumerate(groups) if j != i for b in g]
        vi = values(T, cells, inner, f"inner_{i}")
        vo = values(T, cells, groups[i], f"outer_{i}")
        pick, F = select(vi)
        for c in GRID:
            grid_rows.append({"fold": i, "config": c, "k_local": KEY[c][0], "r_max": KEY[c][1],
                              "feasible": c in F, **{f"inner_{k}": vi[c][k] for k in ("auc_tr", "auc_inv", "J", "d_ref", "local_share")},
                              **{f"bio_{k}": vi["bio"][k] for k in ("auc_tr", "auc_inv", "J")}})
        rep["folds"].append({"fold": i, "bioregion_params": T["params"], "pick": pick, "n_feasible": len(F),
                             "inner": {n: vi[c] for n, c in (("pick", pick), ("bio", "bio"), ("legacy", "legacy"))},
                             "outer": {n: vo[c] for n, c in (("pick", pick), ("bio", "bio"), ("legacy", "legacy"))},
                             "ring_outer": {k: v for k, v in vo.items() if k.startswith("ring_")}})
        for n, c in (("pick", pick), ("bio", "bio"), ("legacy", "legacy")):
            for r in T["regions"]:
                if r["bioregion"] in groups[i]:
                    per_b[n][r["bioregion"]] = {"auc_tr": r["configs"][c]["auc_tr"],
                                                "auc_inv": r["configs"][c]["auc_inv_w"] if r["use_inv"] else None,
                                                "auc_crop_loc_hyb": r["configs"][c].get("auc_crop_loc_hyb"),
                                                "auc_crop_loc_bio": r["configs"][c].get("auc_crop_loc_bio")}
            J[n].append(vo[c]["J"])
            cl = cells[cells.bioregion_id.astype(int).isin(groups[i])]
            outer_cells[n].append(pd.DataFrame({"d": cl[f"d_{c}"], "loc": cl[f"loc_{c}"]}))
    for n in per_b:
        B = per_b[n]
        oc = pd.concat(outer_cells[n])
        rep["pooled_outer"][n] = {
            "auc_tr": float(np.median([v["auc_tr"] for v in B.values() if v["auc_tr"] is not None])),
            "auc_inv": float(np.median([v["auc_inv"] for v in B.values() if v["auc_inv"] is not None])),
            "J": float(np.mean(J[n])), "J_folds": J[n], "d_ref": float(oc.d.mean()), "local_share": float(oc["loc"].mean()),
            "n_bioregions": len(B)}
    for a, b in (("pick", "bio"), ("pick", "legacy"), ("legacy", "bio")):
        rep["paired_outer"][f"{a}-{b}"] = {
            m: boot_median([per_b[a][x][m] - per_b[b][x][m] for x in per_b[a]
                            if per_b[a][x][m] is not None and per_b[b][x][m] is not None]) for m in ("auc_tr", "auc_inv")}
        rep["paired_outer"][f"{a}-{b}"]["J_folds"] = [x - y for x, y in zip(J[a], J[b])]
    loc_only = [per_b["pick"][x]["auc_crop_loc_hyb"] - per_b["pick"][x]["auc_crop_loc_bio"] for x in per_b["pick"]
                if per_b["pick"][x]["auc_crop_loc_hyb"] is not None and per_b["pick"][x]["auc_crop_loc_bio"] is not None]
    rep["paired_outer"]["pick_local_probes_crop_auc_hyb-bio"] = boot_median(loc_only)
    # full data: the same rule on all bioregions and all plots -> deployed local settings
    T, cells = load("full")
    allb = [b for g in groups for b in g]
    vf = values(T, cells, allb, "all")
    pick, F = select(vf)
    rep["full_data"] = {"bioregion_params": T["params"], "pick": pick, "n_feasible": len(F), "feasible": F,
                        "values": {n: vf[c] for n, c in (("pick", pick), ("bio", "bio"), ("legacy", "legacy"))},
                        "rings": {k: v for k, v in vf.items() if k.startswith("ring_")}}
    for c in GRID:
        grid_rows.append({"fold": "full", "config": c, "k_local": KEY[c][0], "r_max": KEY[c][1], "feasible": c in F,
                          **{f"inner_{k}": vf[c][k] for k in ("auc_tr", "auc_inv", "J", "d_ref", "local_share")},
                          **{f"bio_{k}": vf["bio"][k] for k in ("auc_tr", "auc_inv", "J")}})
    pd.DataFrame(grid_rows).to_csv(OUT / "grid_inner.csv", index=False)
    (OUT / "report.json").write_text(json.dumps(rep, indent=1, default=float))
    print(json.dumps({"picks": [f["pick"] for f in rep["folds"]], "n_feasible": [f["n_feasible"] for f in rep["folds"]],
                      "pooled_outer": rep["pooled_outer"], "paired_outer": rep["paired_outer"],
                      "full_pick": pick, "full_values": rep["full_data"]["values"]}, indent=1, default=float))


if __name__ == "__main__":
    main()
