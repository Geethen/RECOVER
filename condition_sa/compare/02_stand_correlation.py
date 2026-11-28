#!/usr/bin/env python
"""Analysis 2 -- stand level: aggregate existing point metrics per abandoned
stand, correlate with the new stand DoR; agreement of condition classes.

GUARDED: needs outputs/data/condition.parquet (04_condition.py). Exits
cleanly if it is not there yet.

Restricted to the 327 unlabelled (abandoned-field) stands with >=1 mapped
existing point (see compare/common.py::load_baseline_with_mapping).

  * Stand DoR: condition.parquet's dor_local/dor_global at --year (default
    2022, the existing method's own epoch) and at the latest available year
    (the new method's most current verdict) -- both reported.
  * Existing side: mean AND median of each of recovery_score, c_eco_sim,
    c_local_sim, composite_gpp, composite_svh, gpp_slope, svh_slope over the
    stand's mapped existing points.
  * Class agreement: new condition_local/condition_global (good_condition /
    indistinguishable / poor_condition / no_data) vs existing recovery_score
    TERCILES computed over these 327 stands' mean recovery_score. No fixed
    good/moderate/poor threshold for recovery_score exists anywhere in
    code/scripts/analysis/* (checked; batch_recovery_degree.py and
    trajectory_recovery_report.py only ever threshold the TREND, never the
    level) -- terciles are therefore this script's own stand-in, not an
    existing-method convention, and are labelled as such throughout.
    Confusion matrix + Cohen's kappa on the 3-way overlap (good_condition /
    indistinguishable+no_data collapsed out / poor_condition vs low/mid/high
    tercile).

Writes compare/figures/02_*.png and compare/results_02_stand.json.

Run:  ~/.pixi/envs/geo/python.exe compare/02_stand_correlation.py [--year 2022]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import numpy as np
import pandas as pd
from sklearn.metrics import cohen_kappa_score, confusion_matrix

EXISTING_METRICS = [
    "recovery_score", "c_eco_sim", "c_local_sim", "composite_gpp",
    "composite_svh", "gpp_slope", "svh_slope",
]
RESULTS_JSON = C.COMPARE / "results_02_stand.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--year", type=int, default=2022,
                    help="probe year for the new stand DoR (default: 2022, "
                         "the existing method's own NLC2022/survey_year epoch)")
    args = ap.parse_args()

    if not C.CONDITION.exists():
        raise SystemExit(
            f"{C.CONDITION} does not exist yet -- 04_condition.py has not "
            "finished. Nothing else to do; re-run this script once it lands.")
    C.FIGURES.mkdir(parents=True, exist_ok=True)

    cond = pd.read_parquet(C.CONDITION)
    cond = cond.assign(stand_id=C.strip_layer_prefix(cond["poly_id"]))
    cond = cond[cond["ref_role"] == "unlabelled"]
    latest_year = int(cond["year"].max())

    base = C.load_baseline_with_mapping()
    agg = base.groupby("stand_id")[EXISTING_METRICS].agg(["mean", "median"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg = agg.reset_index()
    n_pts = base.groupby("stand_id").size().rename("n_existing_points")
    agg = agg.merge(n_pts, on="stand_id")

    def _at(year):
        c = cond[cond["year"] == year][
            ["stand_id", "dor_local", "dor_global", "condition_local",
             "condition_global", "threshold_local", "threshold_global"]]
        return c.add_suffix(f"_y{year}").rename(columns={f"stand_id_y{year}": "stand_id"})

    probe = _at(args.year)
    latest = _at(latest_year) if latest_year != args.year else None

    m = agg.merge(probe, on="stand_id", how="inner")
    if latest is not None:
        m = m.merge(latest, on="stand_id", how="left")
    print(f"{len(m)} unlabelled stands matched (probe year {args.year}"
          + (f", latest year {latest_year}" if latest is not None else "") + ")")

    results = {"year": args.year, "latest_year": latest_year, "n_stands": int(len(m)),
              "correlations": {}, "class_agreement": {}}

    for scope in ("local", "global"):
        dor_col = f"dor_{scope}_y{args.year}"
        print(f"\n=== dor_{scope} @ {args.year} vs existing per-stand aggregates ===")
        results["correlations"][dor_col] = {}
        for metric in EXISTING_METRICS:
            for agg_kind in ("mean", "median"):
                col = f"{metric}_{agg_kind}"
                r = C.corr_report(m[dor_col], m[col], f"{dor_col} vs {col}")
                results["correlations"][dor_col][col] = r
        C.scatter_hexbin(
            m[dor_col], m["recovery_score_mean"],
            xlabel=f"new dor_{scope} ({args.year})",
            ylabel="existing recovery_score (stand mean)",
            title=f"Stand level: dor_{scope} @ {args.year} vs recovery_score\n(n={len(m)})",
            out_path=C.FIGURES / f"02_dor_{scope}_{args.year}_vs_recovery_score.png",
            gridsize=25)

        # ---- class agreement -------------------------------------------------
        cls_col = f"condition_{scope}_y{args.year}"
        if cls_col not in m.columns:
            continue
        terc_edges = np.nanquantile(m["recovery_score_mean"], [0, 1 / 3, 2 / 3, 1])
        terc_labels = ["low_tercile", "mid_tercile", "high_tercile"]
        m[f"existing_tercile_{scope}"] = pd.cut(
            m["recovery_score_mean"], bins=terc_edges, labels=terc_labels,
            include_lowest=True)
        scored = m[m[cls_col].isin(["good_condition", "poor_condition"])].copy()
        if len(scored) >= 5:
            ct = pd.crosstab(scored[cls_col], scored[f"existing_tercile_{scope}"])
            print(f"\ncondition_{scope} (scoreable stands only, "
                  f"n={len(scored)}) x existing recovery_score tercile "
                  "(NOT an existing-method convention -- see docstring):")
            print(ct.to_string())
            # binary kappa: good_condition vs top-2-terciles, poor_condition vs bottom
            y_new = (scored[cls_col] == "good_condition").astype(int)
            y_old = (scored[f"existing_tercile_{scope}"] != "low_tercile").astype(int)
            kappa = float(cohen_kappa_score(y_new, y_old))
            cm = confusion_matrix(y_new, y_old).tolist()
            print(f"  binary read (good_condition vs not-low-tercile): "
                  f"kappa={kappa:.3f}, confusion={cm}")
            results["class_agreement"][scope] = {
                "n_scored": int(len(scored)),
                "crosstab": ct.to_dict(),
                "kappa_binary": kappa,
                "confusion_binary": cm,
                "tercile_edges": terc_edges.tolist(),
            }
        else:
            print(f"\ncondition_{scope}: fewer than 5 good/poor-scoreable stands "
                  f"(n={len(scored)}) -- most stands are 'indistinguishable' or "
                  "'no_data'; class agreement is not meaningful, report the "
                  "continuous correlation above instead")
            results["class_agreement"][scope] = {"n_scored": int(len(scored))}

    RESULTS_JSON.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
