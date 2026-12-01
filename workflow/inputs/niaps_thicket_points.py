#!/usr/bin/env python3
"""Samples the NIAPS invasive-alien-plant raster at the thicket points.

For every point in the thicket point list the script reads the single-band uint8 raster niaps_binary_30m.tif
(read-only) at the point's longitude and latitude. It records the value of the nearest 30 m cell (`niaps`) and the
share of NIAPS cells in the 3 x 3 window around it (`niaps_frac3`). Points outside the raster get niaps = -1 and
niaps_frac3 = NaN; windows that reach the raster edge count cells outside it as not invaded.

Inputs:  data/extracted/aef/thicket/meta.parquet (pid, lon, lat), data/external/niaps_binary_30m.tif
Outputs: data/points/niaps.parquet (pid, niaps, niaps_frac3)
Run:     pixi run python workflow/inputs/niaps_thicket_points.py
"""

import time
from pathlib import Path
import numpy as np
import pandas as pd
import rasterio

import paths
from rasterio.windows import Window


def main():
    start_time = time.time()

    meta_path = paths.EXTRACTED / "aef" / "thicket" / "meta.parquet"
    output_path = paths.POINTS / "niaps.parquet"
    raster_path = paths.EXTERNAL / "niaps_binary_30m.tif"

    print(f"Reading metadata from {meta_path}...")
    meta_df = pd.read_parquet(meta_path)
    n_pts = len(meta_df)
    print(f"Loaded {n_pts} points.")

    print(f"Opening raster {raster_path} (read-only)...")
    with rasterio.open(raster_path, "r") as ds:
        transform = ds.transform
        width = ds.width
        height = ds.height

        print(f"Raster dimensions: width={width}, height={height}, CRS={ds.crs}")

        a = transform.a
        c = transform.c
        e = transform.e
        f = transform.f

        lons = meta_df["lon"].to_numpy()
        lats = meta_df["lat"].to_numpy()

        # Invert affine transform for nearest pixel coordinates (floor):
        # lon = a * col + c => col = (lon - c) / a
        # lat = e * row + f => row = (lat - f) / e
        cols = np.floor((lons - c) / a).astype(np.int64)
        rows = np.floor((lats - f) / e).astype(np.int64)

        niaps = np.full(n_pts, -1, dtype=np.int32)
        niaps_frac3 = np.full(n_pts, np.nan, dtype=np.float64)

        inside_mask = (cols >= 0) & (cols < width) & (rows >= 0) & (rows < height)
        n_inside = int(inside_mask.sum())
        print(f"Points inside raster extent: {n_inside} / {n_pts}")

        print("Sampling raster using windowed reads...")
        sample_start = time.time()
        for i in range(n_pts):
            if not inside_mask[i]:
                continue
            r = rows[i]
            col = cols[i]

            # Fast path for points safely inside the raster boundaries
            if 0 < r < height - 1 and 0 < col < width - 1:
                w = Window(col - 1, r - 1, 3, 3)
                arr = ds.read(1, window=w)
                niaps[i] = int(arr[1, 1])
                niaps_frac3[i] = float(np.count_nonzero(arr > 0) / arr.size)
            else:
                w = Window(col - 1, r - 1, 3, 3)
                arr = ds.read(1, window=w, boundless=True, fill_value=0)
                niaps[i] = int(arr[1, 1])
                niaps_frac3[i] = float(np.count_nonzero(arr > 0) / arr.size)

        sample_elapsed = time.time() - sample_start
        print(f"Sampling completed in {sample_elapsed:.2f} seconds.")

    result_df = pd.DataFrame(
        {
            "pid": meta_df["pid"],
            "niaps": niaps,
            "niaps_frac3": niaps_frac3,
        }
    )

    print(f"Writing output to {output_path}...")
    result_df.to_parquet(output_path, index=False)

    total_elapsed = time.time() - start_time
    print(f"\nExecution finished in {total_elapsed:.2f} seconds.")

    print("\n--- Value Counts of 'niaps' ---")
    val_counts = result_df["niaps"].value_counts(dropna=False).sort_index()
    print(val_counts)

    print("\n--- Summary of 'niaps_frac3' ---")
    print(result_df["niaps_frac3"].describe())

    print("\n--- Output DataFrame Sample ---")
    print(result_df.head(10))


if __name__ == "__main__":
    main()
