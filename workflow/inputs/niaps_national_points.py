"""NIAPS invasive-alien flags at every point of the national sample.

NIAPS (niaps_binary_30m.tif, EPSG:4326) marks 30 m cells with invasive alien plants. For each point this
records the point's own cell (`niaps`) and the share of NIAPS cells in its 3 x 3 window (`niaps_frac3`).
Cells outside the raster count as not invaded. Core NIAPS points (`niaps_frac3 == 1`) form the invaded
contrast pool; points with `niaps_frac3 > 0` are never references.

Input:  data/points/national_points.parquet, data/external/niaps_binary_30m.tif
Output: data/points/niaps_national.parquet (pid, niaps, niaps_frac3); the sample rounds are added by
        sample_table_merge_rounds.py
Run:    pixi run python workflow/inputs/niaps_national_points.py
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import rasterio
from rasterio.windows import Window

import paths

RASTER = paths.EXTERNAL / "niaps_binary_30m.tif"
NAT_CACHE = paths.POINTS / "niaps_national.parquet"


def sample_niaps(df):
    """Centre cell and 3 x 3 fraction of NIAPS at each point (lon/lat)."""
    with rasterio.open(RASTER) as ds:
        inv = ~ds.transform
        c, r = inv * (df["lon"].to_numpy(), df["lat"].to_numpy())
        c, r = np.floor(c).astype(int), np.floor(r).astype(int)
        cen = np.zeros(len(df), np.int8)
        frac = np.zeros(len(df), np.float32)
        for i in range(len(df)):
            a = ds.read(1, window=Window(c[i] - 1, r[i] - 1, 3, 3), boundless=True, fill_value=0)
            cen[i], frac[i] = a[1, 1] > 0, (a > 0).mean()
    return cen, frac


def main():
    N = pd.read_parquet(paths.POINTS / "national_points.parquet")
    cen, frac = sample_niaps(N)
    nc = pd.DataFrame({"pid": N["pid"], "niaps": cen, "niaps_frac3": frac})
    nc.to_parquet(NAT_CACHE, index=False)
    print(f"{len(nc):,} points, NIAPS centre share {nc['niaps'].mean():.3f} -> {NAT_CACHE}")


if __name__ == "__main__":
    main()
