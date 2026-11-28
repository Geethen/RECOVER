"""Old (GPP/SVH recovery score) vs new (DoR) at matched national points, 2022.

The old method scored only pixels it had already classed as recovering
(code/data/recovery_scores_bio*.parquet); the new one scores every abandoned
point of the national run (national/data/scores.parquet). An abandoned point is
matched to the nearest old pixel within 30 m (one 30 m pixel).

Output: national/data/old_vs_new_points.json
"""
from __future__ import annotations

import json
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]
MATCH_M = 30.0
ALBERS = ("+proj=aea +lat_0=0 +lon_0=25 +lat_1=-24 +lat_2=-33 "
          "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def main():
    f = (CODE / "data" / "recovery_scores_bio*.parquet").as_posix()
    old = duckdb.connect().execute(
        f"SELECT latitude, longitude, recovery_score FROM read_parquet('{f}', union_by_name=true)").df()
    x, y = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True).transform(
        old["longitude"].to_numpy(), old["latitude"].to_numpy())
    sc = pd.read_parquet(HERE / "data" / "scores.parquet")
    ab = sc[sc["role"] == "unlabelled"]
    d, j = cKDTree(np.c_[x, y]).query(ab[["x", "y"]].to_numpy())
    m = d < MATCH_M
    a = ab[m].copy()
    a["old"] = old["recovery_score"].to_numpy()[j[m]]
    a["tercile"] = pd.qcut(a["old"], 3, labels=["low", "mid", "high"])
    res = {"n_old_pixels": int(len(old)), "n_abandoned": int(len(ab)), "n_matched": int(m.sum()),
           "n_bioregions": int(a["bioregion_id"].nunique()),
           "share_good_local_matched": round(float((a["condition_local"] == "good_condition").mean()), 3)}
    for s in ("local", "global"):
        r = spearmanr(a[f"dor_{s}"], a["old"], nan_policy="omit")
        res[f"spearman_{s}"] = round(float(r.statistic), 3)
    within = [spearmanr(g["dor_local"], g["old"], nan_policy="omit").statistic
              for _, g in a.groupby("bioregion_id") if len(g) >= 50]
    res["within_bioregion_spearman_local"] = {"n_bioregions": len(within),
                                              "median": round(float(np.median(within)), 3),
                                              "min": round(float(np.min(within)), 3),
                                              "max": round(float(np.max(within)), 3)}
    res["old_tercile_ranges"] = a.groupby("tercile", observed=True)["old"].agg(
        ["min", "max"]).round(1).to_dict(orient="index")
    res["condition_local_by_old_tercile"] = pd.crosstab(
        a["tercile"], a["condition_local"], normalize="index").round(3).to_dict(orient="index")
    (HERE / "data" / "old_vs_new_points.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


if __name__ == "__main__":
    main()
