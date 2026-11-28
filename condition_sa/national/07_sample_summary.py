"""Summaries of the national block-sample run (05_point_years.py --scope sample).

  * trajectory mix (local and global anchor) by role -- natural points should sit
    at ~2% improving / ~2% declining by construction of the gate; cropland and
    abandoned land are read against that
  * trajectory mix of abandoned points per bioregion, with counts
  * share of abandoned points in good condition per year 2017-2025 (threshold
    re-fitted every year), and median DoR per role per year

Output: national/data/aef/sample/summary_sample.json, summary_sample_bioregion.csv
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
SDIR = HERE / "data" / "aef" / "sample"


def mix(df: pd.DataFrame, by: str) -> dict:
    t = pd.crosstab(df[by], df["trajectory"], normalize="index").round(4)
    t["n"] = df.groupby(by).size()
    return t.to_dict(orient="index")


def main():
    meta = pd.read_parquet(SDIR / "meta.parquet")
    tr = pd.read_parquet(SDIR / "point_trajectory.parquet").merge(
        meta[["pid", "role", "bioregion_id", "cultivated_test"]], on="pid")
    tr["group"] = tr["role"].where(~tr["cultivated_test"].astype(bool), "cropland")
    sc = pd.read_parquet(SDIR / "point_year_scores.parquet")
    out = {"n_points": int(meta["pid"].nunique()),
           "n_abandoned": int((meta["role"] == "unlabelled").sum()),
           "n_bioregions_with_trajectory": int(tr["bioregion_id"].nunique())}
    for anchor in ("local", "global"):
        out[f"trajectory_by_group_{anchor}"] = mix(tr[tr["anchor"] == anchor], "group")
    ab = tr[(tr["role"] == "unlabelled") & (tr["anchor"] == "local")]
    per_bio = pd.crosstab(ab["bioregion_id"], ab["trajectory"], normalize="index").round(3)
    per_bio["n"] = ab.groupby("bioregion_id").size()
    per_bio.to_csv(SDIR / "summary_sample_bioregion.csv")

    u = sc[sc["role"] == "unlabelled"]
    dec = u[u["condition_local"].isin(["good_condition", "poor_condition"])]
    out["share_good_local_by_year"] = (dec.groupby("year")["condition_local"]
                                       .apply(lambda s: round(float((s == "good_condition").mean()), 4))
                                       .to_dict())
    grp = sc["role"].where(~sc["cultivated_test"].astype(bool), "cropland")
    out["median_dor_local_by_year"] = (sc.assign(group=grp).groupby(["group", "year"])["dor_local"]
                                       .median().round(4).unstack().to_dict(orient="index"))
    (SDIR / "summary_sample.json").write_text(json.dumps(out, indent=1, default=str))
    print(json.dumps(out, indent=1, default=str))
    print(per_bio[per_bio["n"] >= 100].sort_values("n", ascending=False).to_string())


if __name__ == "__main__":
    main()
