#!/usr/bin/env python
"""Byte-identity check: gdal shard vs loader shard vs the real polygon_pixels.parquet.

Compares three things for one (year, tile_id) shard:
  1. gdal-extracted rows vs loader-extracted rows (from bench_shard.py --out files)
  2. both vs the matching rows of outputs/data/polygon_pixels.parquet (the real,
     already-shipped pipeline output for this AOI), matched on (year, utm_zone, x, y)

All comparisons are on the dequantised float32 A00..A63 values actually
returned by extract_from_tile -- i.e. downstream of AEF_DEQUANT, exactly what
02_extract_embeddings.py writes to polygon_pixels.parquet.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

BANDS = [f"A{i:02d}" for i in range(64)]
REAL_POLY_PIXELS = Path("C:/Users/geethen.singh/projects/postdoc2/code/condition_sa/"
                         "outputs/data/polygon_pixels.parquet")


def _load(path: str) -> pd.DataFrame:
    df = pd.read_parquet(path)
    return df.sort_values(["x", "y", "poly_id"]).reset_index(drop=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--gdal", required=True)
    ap.add_argument("--loader", required=True)
    ap.add_argument("--year", type=int, required=True)
    args = ap.parse_args()

    g = _load(args.gdal)
    l = _load(args.loader)

    print(f"gdal rows: {len(g)}  loader rows: {len(l)}")
    if len(g) != len(l):
        print("MISMATCH: different row counts between backends")
    else:
        same_xy = np.array_equal(g[["x", "y", "poly_id"]].to_numpy(),
                                  l[["x", "y", "poly_id"]].to_numpy())
        print(f"same (x, y, poly_id) rows, same order after sort: {same_xy}")
        gv, lv = g[BANDS].to_numpy(), l[BANDS].to_numpy()
        exact = np.array_equal(gv, lv)
        print(f"gdal == loader, exact float32 equality on A00..A63: {exact}")
        if not exact:
            close = np.allclose(gv, lv, rtol=0, atol=0, equal_nan=True)
            maxdiff = np.nanmax(np.abs(gv - lv))
            print(f"  allclose(atol=0): {close}, max |diff| = {maxdiff}")

    real = pd.read_parquet(REAL_POLY_PIXELS)
    real = real[real["year"] == args.year]
    if real.empty:
        print(f"(no rows in the real polygon_pixels.parquet for year {args.year} "
              "-- skipping the real-output comparison)")
        return

    for name, df in [("gdal", g), ("loader", l)]:
        merged = df.merge(real, on=["poly_id", "year", "x", "y"], suffixes=("_bench", "_real"))
        print(f"{name}: {len(merged)}/{len(df)} bench rows matched by "
              f"(poly_id, year, x, y) in the real polygon_pixels.parquet")
        if len(merged):
            bv = merged[[f"{b}_bench" for b in BANDS]].to_numpy()
            rv = merged[[f"{b}_real" for b in BANDS]].to_numpy()
            exact = np.array_equal(bv, rv)
            print(f"  {name} vs real polygon_pixels.parquet, exact equality: {exact}")
            if not exact:
                print(f"  max |diff| = {np.nanmax(np.abs(bv - rv))}")


if __name__ == "__main__":
    main()
