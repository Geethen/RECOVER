#!/usr/bin/env python
"""Phase-2 follow-up: abandoned stands' condition-class split, and how DoR
relates to the 03c natural-null-calibrated, reference-anchored trajectory
class.

05_validate.py's own "4. condition vs trajectory" table (logs/05_validate.log)
uses the RAW (un-anchored, gate=None p-value) trajectory pooled over ALL
roles (god+dårlig+unlabelled). This script instead uses the 03c-calibrated,
LOCAL-anchored, 2%-FPR-gated stand-level trajectory class (the one
COMPARISON.md §3.6 argues should replace the raw one), restricted to
UNLABELLED (abandoned-field) stands specifically, matched against the real
condition.parquet now that 04_condition.py has finished.

Recomputes ONLY the stand-grain anchored fit + gate (cheap, ~2,821 rows, no
pixel-grain refit) via common.py, reusing the exact same reference series/
gate logic as 03b/03c.

Writes compare/results_06_condition_vs_gated_trajectory.json.

Run:  ~/.pixi/envs/geo/python.exe compare/06_condition_vs_gated_trajectory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import pandas as pd

RESULTS_JSON = C.COMPARE / "results_06_condition_vs_gated_trajectory.json"
PCTL = 2.0  # primary gate from §3.6


def gated_stand_trajectory() -> pd.DataFrame:
    polygons = C.stand_centroids()
    g_ref = C.global_reference()
    neigh = C.local_neighbours(polygons)
    l_ref = C.local_reference(polygons, neigh)

    traj = pd.read_parquet(C.require(C.TRAJECTORY))
    raw = traj[C.CYR].to_numpy(dtype="float64")
    groups = traj["forest_type"].to_numpy()
    lr = traj[["poly_id"]].merge(l_ref, on="poly_id", how="left")[C.CYR].to_numpy(dtype="float64")

    meta = traj[["poly_id", "ref_role"]].reset_index(drop=True)
    block_of = polygons.set_index("poly_id")["block"]
    meta["block"] = meta["poly_id"].map(block_of)
    feat = pd.concat([meta, C.fit_anchored(raw - lr, groups)], axis=1)

    labels, gates, pooled = C.calibrate_and_classify_leave_block_out(feat, PCTL)
    feat = feat.assign(trajectory_gated=labels)
    print(f"local-anchored, {PCTL:g}% gate, pooled=({pooled[0]:+.4f}, {pooled[1]:+.4f})")
    return feat[["poly_id", "ref_role", "trajectory_gated", "sen_slope"]]


def main():
    cond = pd.read_parquet(C.require(C.CONDITION))
    abandoned_ids = set(cond.loc[cond["ref_role"] == "unlabelled", "poly_id"])

    gated = gated_stand_trajectory()
    gated = gated[gated["poly_id"].isin(abandoned_ids)]

    results = {}
    for year, label in [(2022, "survey_year_2022"), (2025, "latest_2025")]:
        c = cond[(cond["year"] == year) & (cond["ref_role"] == "unlabelled")]
        print(f"\n=== abandoned stands, year={year} ({len(c)} stands) ===")
        yr_res = {}
        for scope in ("local", "global"):
            split = c[f"condition_{scope}"].value_counts()
            split_pct = c[f"condition_{scope}"].value_counts(normalize=True).round(3)
            print(f"\ncondition_{scope} split:")
            print(pd.concat([split, split_pct], axis=1, keys=["n", "frac"]).to_string())
            yr_res[scope] = {"n": split.to_dict(), "frac": split_pct.to_dict()}

            m = c.merge(gated, on="poly_id", how="left")
            ct = pd.crosstab(m["trajectory_gated"], m[f"condition_{scope}"])
            print(f"\n03c-gated trajectory x condition_{scope}:")
            print(ct.to_string())
            med = m.groupby("trajectory_gated")[f"dor_{scope}"].agg(["count", "median", "std"])
            print(f"\ndor_{scope} by 03c-gated trajectory class:")
            print(med.to_string())
            yr_res[scope]["crosstab_vs_gated_trajectory"] = ct.to_dict()
            yr_res[scope]["dor_by_gated_trajectory"] = med.reset_index().to_dict(orient="records")
        results[label] = yr_res

    RESULTS_JSON.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")


if __name__ == "__main__":
    main()
