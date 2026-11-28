#!/usr/bin/env python
"""Review suggestion 1 (2026-10-13): one framework -- trajectory = trend of the
yearly condition score itself, scored against a contemporaneous good pool.

The deployed trajectory (03_trajectory.py) projects each year's embedding on a
fixed raw-space centroid axis, z-scores it and needs reference-anchoring plus a
natural-null gate (03b/03c) to stop a region-wide climate drift reading as
"improving". Here the yearly stand DoR from 04_condition.py is trended directly:

  * condition each year = stand DoR (global and local scope), scored against
    the donors' FIXED pixel cohort observed in the SAME year
    (`04_condition.py --good-year probe`); the bad end was already same-year,
    so both ends move with the probe's year;
  * trajectory = Theil-Sen slope of that series on calendar years (DoR units
    per year), Mann-Kendall reported, classified by a slope gate fitted at 2%
    each side on the natural (`good`) stands of the OTHER knndm folds; stands
    in no fold (abandoned) use the gate fitted on all natural stands.

Compared, at stand grain, with the same recipe on the anchor-year run
(`outputs_pre_contemp_20261013/`: good pool pinned to 2022) and with 03c (axis,
anchored, block-calibrated). Checks:
  1. drift: yearly median DoR per role, and its range over years;
  2. year-to-year verdict stability: abandoned / natural stands' condition
     class in 2022 vs 2025, and the share of stand-years per class by year;
  3. trajectory rates by role (natural = held-out FPR, should be ~2% a side;
     cultivated land is cropped throughout, so `improving` there is mostly
     false alarm);
  4. abandoned stands: slope vs the existing method's gpp_slope, svh_slope,
     recovery_score (stand means; Spearman).
Writes compare/results_08_condition_trajectory.json.
Run:  pixi run python compare/08_condition_trajectory.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C  # noqa: E402

from condition.trend import calibrate_slope_gate, theil_sen_mann_kendall  # noqa: E402

RUNS = {"contemporaneous": C.OUT_DATA / "condition.parquet",
        "anchor2022": C.ROOT / "_archive" / "outputs_pre_contemp_20261013" / "data" / "condition.parquet"}
YEARS = list(range(2017, 2026))
PCTL = 2.0
OUT = C.COMPARE / "results_08_condition_trajectory.json"


def trend_table(cond: pd.DataFrame, col: str) -> pd.DataFrame:
    wide = cond.pivot_table(index="poly_id", columns="year", values=col, aggfunc="first")
    wide = wide.reindex(columns=YEARS)            # column position == calendar year
    tr = theil_sen_mann_kendall(wide.to_numpy(float))
    tr.index = wide.index
    return tr[["sen_slope", "mk_p", "n_valid"]]


def classify(feat: pd.DataFrame) -> pd.Series:
    """Gate from natural stands of the other folds; all natural stands for no-fold stands."""
    cls = pd.Series("no_data", index=feat.index, dtype=object)
    nat = feat["ref_role"] == "good"
    fold = feat["cv_fold"]
    gates = {}
    for f in list(pd.unique(fold.dropna())) + [None]:
        if f is None:
            m = fold.isna()
            g = calibrate_slope_gate(feat.loc[nat, "sen_slope"], PCTL)
        else:
            m = fold == f
            g = calibrate_slope_gate(feat.loc[nat & (fold != f) & fold.notna(), "sen_slope"], PCTL)
        gates[str(f)] = g
        s = feat.loc[m, "sen_slope"]
        c = np.where(s > g[1], "improving", np.where(s < g[0], "declining", "stable"))
        c = np.where(np.isfinite(s) & (feat.loc[m, "n_valid"] >= 6), c, "no_data")
        cls[m] = c
    return cls, gates


def rates(df, col):
    t = pd.crosstab(df["ref_role"], df[col], normalize="index").round(4)
    return {r: t.loc[r].to_dict() for r in t.index}


def baseline_stand_means() -> pd.DataFrame:
    b = C.load_baseline_with_mapping()
    return b.groupby("stand_id")[["gpp_slope", "svh_slope", "recovery_score"]].mean()


def main():
    base = baseline_stand_means()
    res = {}
    for run, path in RUNS.items():
        cond = pd.read_parquet(path)
        meta = cond.drop_duplicates("poly_id").set_index("poly_id")[["ref_role", "cv_fold"]]
        R = {}
        for scope in ("global", "local"):
            col = f"dor_{scope}"
            r = {}
            med = cond.groupby(["year", "ref_role"])[col].median().unstack()
            r["median_by_year"] = med.round(4).to_dict()
            r["median_range_over_years"] = (med.max() - med.min()).round(4).to_dict()
            # separation that survives the drift: natural minus cultivated, per year
            r["nat_minus_crop_by_year"] = (med["good"] - med["bad"]).round(4).to_dict()
            cc = f"condition_{scope}"
            share = (cond.assign(g=cond[cc] == "good_condition")
                     .groupby(["ref_role", "year"])["g"].mean().unstack().round(4))
            r["share_good_condition_by_year"] = share.to_dict(orient="index")
            w = cond.pivot_table(index="poly_id", columns="year", values=cc, aggfunc="first")
            if 2022 in w and 2025 in w:
                sw = (w[2022] != w[2025]).groupby(meta["ref_role"]).mean()
                r["class_changed_2022_vs_2025"] = sw.round(4).to_dict()
            feat = trend_table(cond, col).join(meta)
            feat["cls"], gates = classify(feat)
            r["gate_all_natural"] = gates["None"]
            r["trajectory_rates"] = rates(feat, "cls")
            r["median_slope_by_role"] = feat.groupby("ref_role")["sen_slope"].median().round(5).to_dict()
            ab = feat[feat["ref_role"] == "unlabelled"].copy()
            ab["stand_id"] = C.strip_layer_prefix(pd.Series(ab.index, index=ab.index))
            ab = ab.join(base, on="stand_id")
            r["abandoned_vs_existing_spearman"] = {
                k: {"rho": float(spearmanr(ab["sen_slope"], ab[k], nan_policy="omit").statistic),
                    "n": int(ab[["sen_slope", k]].dropna().shape[0])}
                for k in ("gpp_slope", "svh_slope", "recovery_score")}
            R[scope] = r
        res[run] = R
    # 03c reference for the same rates
    c3 = json.loads((C.COMPARE / "results_03c_null_gate.json").read_text())
    res["03c_axis_anchored_gate2"] = {s: c3["stand"]["2.0"][s]["rates_by_role"] for s in ("global", "local")}
    OUT.write_text(json.dumps(res, indent=1, default=float))

    for run in RUNS:
        for scope in ("global", "local"):
            r = res[run][scope]
            print(f"\n=== {run} / {scope}")
            print("median DoR range over years:", r["median_range_over_years"])
            print("natural - cultivated by year:", r["nat_minus_crop_by_year"])
            print("class changed 2022 vs 2025:", r.get("class_changed_2022_vs_2025"))
            print("share good_condition, abandoned by year:",
                  r["share_good_condition_by_year"].get("unlabelled"))
            print("trajectory rates:", json.dumps(r["trajectory_rates"]))
            print("abandoned slope vs existing:", json.dumps(r["abandoned_vs_existing_spearman"]))
    print("\n03c:", json.dumps(res["03c_axis_anchored_gate2"]))


if __name__ == "__main__":
    main()
