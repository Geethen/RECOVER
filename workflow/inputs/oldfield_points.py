"""Builds the point list for scoring every old-field pixel.

Old-field pixels are the 30 m pixels of the secondary-natural layer (`sec_nat_1990rc == 10`) in
abandoned_ag_gpp_2000_2022_SA.parquet (33.4 M rows, with GPP and vegetation height 2000-2022, SANLC 2022 class and
ecoregion per pixel). For each pixel the script adds:
  x, y          Albers coordinates (the CRS of the bioregion raster, as for the national points)
  bioregion_id  nearest cell of bioregions_30m.tif
  niaps, niaps_frac3  nearest NIAPS cell of niaps_binary_30m.tif and the share of NIAPS cells in its 3 x 3 window
                (as in workflow/inputs/niaps_thicket_points.py)
  cell          AEF tile key used to shard the extraction (as tile_keys in workflow/inputs/embeddings_extract.py, here
                computed on integer codes to save memory)
Duplicate coordinates (to 1e-5 deg) are dropped. `pid` is an int64 row number. The rasters are read in horizontal
strips, so the 2-3 GB files never sit in memory whole.

Inputs:  data/external/abandoned_ag_gpp_2000_2022_SA.parquet, data/external/bioregions_30m.tif,
         data/external/niaps_binary_30m.tif
Outputs: data/extracted/aef/abandoned/points.parquet
Run:     pixi run python workflow/inputs/oldfield_points.py
"""
from __future__ import annotations

import paths
import time
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

SRC = paths.EXTERNAL / "abandoned_ag_gpp_2000_2022_SA.parquet"
BIO = paths.EXTERNAL / "bioregions_30m.tif"
NIAPS = paths.EXTERNAL / "niaps_binary_30m.tif"
OUT = paths.EXTRACTED / "aef" / "abandoned"
TILE_M = 81_920
STRIP = 2048


def sample_strips(path, cols, rows, frac3=False):
    """Nearest-cell value (and optionally the 3x3 fraction > 0) at integer (col, row), reading the
    raster in horizontal strips so the 2-3 GB rasters never sit in memory whole."""
    with rasterio.open(path) as s:
        W, H = s.width, s.height
        val = np.full(len(cols), -1, np.int32)
        fr = np.full(len(cols), np.nan, np.float32) if frac3 else None
        inside = (cols >= 0) & (cols < W) & (rows >= 0) & (rows < H)
        order = np.argsort(rows, kind="stable")
        order = order[inside[order]]
        r_sorted = rows[order]
        for r0 in range(0, H, STRIP):
            a, b = np.searchsorted(r_sorted, [r0, r0 + STRIP])
            if a == b:
                continue
            idx = order[a:b]
            lo, hi = max(r0 - 1, 0), min(r0 + STRIP + 1, H)
            arr = s.read(1, window=rasterio.windows.Window(0, lo, W, hi - lo))
            rr, cc = rows[idx] - lo, cols[idx]
            val[idx] = arr[rr, cc]
            if frac3:
                pad = np.pad(arr > 0, 1, constant_values=False).astype(np.uint8)
                acc = np.zeros(len(idx), np.uint8)
                for dr in (0, 1, 2):
                    for dc in (0, 1, 2):
                        acc += pad[rr + dr, cc + dc]
                # 3x3 window clipped at the raster edge counts only cells inside it
                nr = np.minimum(rows[idx] + 1, H - 1) - np.maximum(rows[idx] - 1, 0) + 1
                nc = np.minimum(cc + 1, W - 1) - np.maximum(cc - 1, 0) + 1
                fr[idx] = acc / (nr * nc)
    return val, fr


def main():
    t0 = time.time()
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    df = con.sql(f"""
        select longitude lon, latitude lat, GPP_2022 gpp_2022, SVH_2022 svh_2022, sanlc_2022, eco_id
        from '{SRC.as_posix()}'
        where longitude is not null and latitude is not null
        qualify row_number() over (partition by round(longitude, 5), round(latitude, 5) order by longitude) = 1
    """).df()
    df.insert(0, "pid", np.arange(len(df), dtype=np.int64))
    print(f"{len(df):,} abandoned pixels ({time.time() - t0:.0f}s)", flush=True)
    lon, lat = df["lon"].to_numpy(), df["lat"].to_numpy()

    with rasterio.open(BIO) as s:
        x, y = Transformer.from_crs(4326, s.crs, always_xy=True).transform(lon, lat)
        tb = s.transform
    df["x"], df["y"] = np.asarray(x), np.asarray(y)
    col = np.floor((df["x"].to_numpy() - tb.c) / tb.a).astype(np.int64)
    row = np.floor((df["y"].to_numpy() - tb.f) / tb.e).astype(np.int64)
    df["bioregion_id"], _ = sample_strips(BIO, col, row)
    print(f"bioregions sampled ({time.time() - t0:.0f}s)", flush=True)

    with rasterio.open(NIAPS) as s:
        tn = s.transform
    col = np.floor((lon - tn.c) / tn.a).astype(np.int64)
    row = np.floor((lat - tn.f) / tn.e).astype(np.int64)
    ni, nf = sample_strips(NIAPS, col, row, frac3=True)
    df["niaps"], df["niaps_frac3"] = ni, nf
    print(f"NIAPS sampled ({time.time() - t0:.0f}s)", flush=True)

    zone = (np.floor((lon + 180) / 6).astype(int) + 1)
    cell = np.empty(len(df), dtype=object)
    for z in np.unique(zone):
        m = zone == z
        ux, uy = Transformer.from_crs(4326, 32700 + int(z), always_xy=True).transform(lon[m], lat[m])
        tx, ty = (np.asarray(ux) // TILE_M).astype(np.int64), (np.asarray(uy) // TILE_M).astype(np.int64)
        code = tx * 100_000 + ty
        u, inv = np.unique(code, return_inverse=True)
        lab = np.array([f"{z}_{c // 100_000}_{c % 100_000}" for c in u], dtype=object)
        cell[m] = lab[inv]
    df["cell"] = pd.Categorical(cell)
    df.to_parquet(OUT / "points.parquet", index=False)
    print(f"wrote {OUT / 'points.parquet'}: {len(df):,} pixels, {df['cell'].nunique()} tiles, "
          f"bioregion missing {(df['bioregion_id'] <= 0).sum():,} ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
