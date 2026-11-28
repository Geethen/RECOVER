"""Merge the round-2 re-extracted tiles (19c_fill_failed_tiles_r2.py, 2026-10-25) into the abandoned-pixel inputs.

As 20_fill_points.py, but appended on top of the round-1 result instead of the original extraction, so that every
existing pid (and so every existing AEF shard and score) is unchanged:
1. code/data/abandoned_ag_gpp_2000_2022_SA_filled.parquet gets the new rows whose coordinates (5 decimals) are not
   already in it; the round-1 file is kept as abandoned_ag_gpp_2000_2022_SA_filled_r1.parquet.
2. national/data/aef/abandoned/points.parquet gets the new pixels appended with pids after the current maximum; the
   round-1 file is kept as points_prefill2.parquet. The new pixels are also written to points_fill2.parquet for
   15_extract_abandoned.py --points points_fill2.parquet --tag fill2_.
Run: pixi run python national/20c_fill_points_r2.py
"""

import glob
import importlib.util
import shutil
import time

import duckdb
import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
import rasterio
from pyproj import Transformer

_s = importlib.util.spec_from_file_location("p14", __file__.replace("20c_fill_points_r2.py", "14_abandoned_points.py"))
p14 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(p14)
SRC, OUT = p14.SRC, p14.OUT
FILL = SRC.parent / "abandoned_fill2"
FILLED = SRC.with_name("abandoned_ag_gpp_2000_2022_SA_filled.parquet")
BASE = SRC.with_name("abandoned_ag_gpp_2000_2022_SA_filled_r1.parquet")


def main():
    t0 = time.time()
    if not BASE.exists():
        shutil.copy(FILLED, BASE)
    files = [f for f in glob.glob(str(FILL / "*.parquet"))]
    new = pd.concat([pd.read_parquet(f) for f in files if pq.ParquetFile(f).metadata.num_rows], ignore_index=True)
    cols = pq.ParquetFile(BASE).schema_arrow.names
    new = new[[c for c in cols if c in new.columns]]
    new["lon5"], new["lat5"] = np.round(new.longitude, 5), np.round(new.latitude, 5)
    new = new.drop_duplicates(["lon5", "lat5"])
    con = duckdb.connect()
    con.register("nk", new[["lon5", "lat5"]])
    old = con.sql(f"select distinct round(longitude, 5) lon5, round(latitude, 5) lat5 from '{BASE.as_posix()}' "
                  "join nk on round(longitude, 5) = nk.lon5 and round(latitude, 5) = nk.lat5").df()
    new = new.merge(old.assign(_old=1), on=["lon5", "lat5"], how="left")
    new = new[new._old.isna()].drop(columns=["_old", "lon5", "lat5"])
    print(f"{len(new):,} new pixels from {len(files)} sub-tiles ({len(old):,} already present) "
          f"({time.time() - t0:.0f}s)", flush=True)

    # match the original's types: geo is str(dict); pixel_id an int64 (offset so it cannot clash)
    new["geo"] = new["geo"].map(str)
    new["pixel_id"] = np.arange(len(new), dtype=np.int64) + 2 * 10 ** 12
    sch = pq.ParquetFile(BASE).schema_arrow
    for f in sch:
        if pa.types.is_integer(f.type):
            new[f.name] = new[f.name].astype(np.int64)
        elif pa.types.is_floating(f.type):
            new[f.name] = new[f.name].astype(f.type.to_pandas_dtype())
    w = pq.ParquetWriter(FILLED.with_suffix(".tmp"), pq.ParquetFile(BASE).schema_arrow, compression="zstd")
    pf = pq.ParquetFile(BASE)
    for rg in range(pf.metadata.num_row_groups):
        w.write_table(pf.read_row_group(rg))
    w.write_table(pa.Table.from_pandas(new[cols], schema=pf.schema_arrow, preserve_index=False))
    w.close()
    FILLED.with_suffix(".tmp").replace(FILLED)
    print(f"wrote {FILLED.name} ({time.time() - t0:.0f}s)", flush=True)

    if not (OUT / "points_prefill2.parquet").exists():
        shutil.copy(OUT / "points.parquet", OUT / "points_prefill2.parquet")
    pts = pd.read_parquet(OUT / "points_prefill2.parquet")            # re-runs append to the same base
    df = pd.DataFrame({"lon": new.longitude.to_numpy(), "lat": new.latitude.to_numpy(),
                       "gpp_2022": new.GPP_2022.to_numpy(), "svh_2022": new.SVH_2022.to_numpy(),
                       "sanlc_2022": new.sanlc_2022.to_numpy(), "eco_id": new.eco_id.to_numpy()})
    df.insert(0, "pid", np.arange(len(df), dtype=np.int64) + int(pts.pid.max()) + 1)
    lon, lat = df.lon.to_numpy(), df.lat.to_numpy()
    with rasterio.open(p14.BIO) as s:
        x, y = Transformer.from_crs(4326, s.crs, always_xy=True).transform(lon, lat)
        tb = s.transform
    df["x"], df["y"] = np.asarray(x), np.asarray(y)
    col = np.floor((df.x.to_numpy() - tb.c) / tb.a).astype(np.int64)
    row = np.floor((df.y.to_numpy() - tb.f) / tb.e).astype(np.int64)
    df["bioregion_id"], _ = p14.sample_strips(p14.BIO, col, row)
    with rasterio.open(p14.NIAPS) as s:
        tn = s.transform
    col = np.floor((lon - tn.c) / tn.a).astype(np.int64)
    row = np.floor((lat - tn.f) / tn.e).astype(np.int64)
    df["niaps"], df["niaps_frac3"] = p14.sample_strips(p14.NIAPS, col, row, frac3=True)
    zone = np.floor((lon + 180) / 6).astype(int) + 1
    cell = np.empty(len(df), dtype=object)
    for z in np.unique(zone):
        m = zone == z
        ux, uy = Transformer.from_crs(4326, 32700 + int(z), always_xy=True).transform(lon[m], lat[m])
        tx, ty = (np.asarray(ux) // p14.TILE_M).astype(np.int64), (np.asarray(uy) // p14.TILE_M).astype(np.int64)
        cell[m] = [f"{z}_{a}_{b}" for a, b in zip(tx, ty)]
    df["cell"] = cell
    df = df[pts.columns.tolist()]
    df.to_parquet(OUT / "points_fill2.parquet", index=False)
    allp = pd.concat([pts.assign(cell=pts.cell.astype(str)), df], ignore_index=True)
    allp["cell"] = pd.Categorical(allp.cell)
    allp.to_parquet(OUT / "points.tmp.parquet", index=False)
    (OUT / "points.tmp.parquet").replace(OUT / "points.parquet")
    print(f"points.parquet: {len(pts):,} + {len(df):,} = {len(allp):,}; new pixels in "
          f"{df.cell.nunique()} AEF tiles, bioregion missing {(df.bioregion_id <= 0).sum():,} "
          f"({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
