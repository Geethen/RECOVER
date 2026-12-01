"""Calculates the distance from every sample point to the nearest old-field pixel.

Reference rule: an untransformed point is in the reference (good) pool only if it is more than old_km
(scorer.CONFIGS; 2 km in the deployed setting) from every old-field pixel, so that no old field is compared with
references on or next to other old fields. The rule applies to the reference pool only; the converted,
adjacent-bioregion and invaded pools keep the per-probe 3 km exclusion alone. This script only computes the distance
d_old_m; the buffer distance is applied in common/scorer.py. Old fields are all 35.9 M pixels of the old-field layer
(fields cultivated in the
1960s that were natural in SANLC 1990), whatever their SANLC 2022 class. Distances are capped: points farther than
10 km from an old field get inf.

Inputs:  data/extracted/aef/abandoned/points.parquet, data/points/national_points_v3.parquet,
         data/points/points.parquet (thicket blocks and SBAPP plots)
Outputs: data/points/old_field_dist_v3.parquet (pid, d_old_m) for the national points and
         data/points/old_field_dist_points.parquet (pid, d_old_m) for the thicket points
Run:     pixi run python workflow/inputs/oldfield_distance.py
"""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import paths
import shared

CAP = 10_000.0


def main():
    P = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet",
                        columns=["x", "y"])
    tree = cKDTree(P[["x", "y"]].to_numpy())
    for src, dst in (("national_points_v3.parquet", "old_field_dist_v3.parquet"),
                     ("points.parquet", "old_field_dist_points.parquet")):
        N = pd.read_parquet(paths.POINTS / src, columns=["pid", "x", "y"])
        d, _ = tree.query(N[["x", "y"]].to_numpy(), distance_upper_bound=CAP, workers=-1)
        out = pd.DataFrame({"pid": N.pid, "d_old_m": d.astype(np.float32)})
        out.to_parquet(paths.POINTS / dst, index=False)
        print(f"{src}: {len(out):,} points, within {shared.EXCL_M / 1e3:.0f} km of an old field "
              f"{np.mean(d <= shared.EXCL_M):.1%}", flush=True)


if __name__ == "__main__":
    main()
