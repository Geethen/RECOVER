"""Samples Copernicus GLO-30 terrain covariates at the Albany points from Google Earth Engine.

Source: COPERNICUS/DEM/GLO30 (band DEM, 30 m), mosaicked and given the first tile's projection so that terrain
operators (slope, focal windows) work. Bands sampled at every point:
  elev    DEM at 30 m
  elev90  DEM focal mean, 45 m radius (about a 90 m footprint)
  slope   ee.Terrain.slope(DEM), degrees
  tpi990  DEM minus DEM focal mean at 495 m radius (990 m topographic position)
Sampled with reduceRegions(first, scale=30, tileScale=4), in batches of 2,000 points, 8 requests in flight.
The script is resumable per batch. Batches are kept in a folder named by a hash of the point list and the band
definitions, so a changed point list or band set never reuses old batches.

Inputs:  data/points/dem_points_b20.parquet (pid, lon, lat)
Outputs: data/points/dem_cop30_b20.parquet (pid, elev, elev90, slope, tpi990; pid keeps its input dtype);
         batches in data/points/dem_batches_b20/<key>/
Run:     pixi run -e gee python workflow/inputs/dem_covariates_albany.py
"""
import paths
import os
import concurrent.futures as cf
import hashlib
import time
from pathlib import Path

import ee
import pandas as pd

BATCH = 2000
COLS = ["elev", "elev90", "slope", "tpi990"]

ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"))
_col = ee.ImageCollection("COPERNICUS/DEM/GLO30")
dem = _col.select("DEM").mosaic().setDefaultProjection(_col.first().select("DEM").projection())
STACK = ee.Image.cat([
    dem.rename("elev"),
    dem.focalMean(radius=45, units="meters").rename("elev90"),
    ee.Terrain.slope(dem).rename("slope"),
    dem.subtract(dem.focalMean(radius=495, units="meters")).rename("tpi990"),
]).toFloat()


def one(k, d, OUT):
    f = OUT / f"b{k:04d}.parquet"
    if f.exists():
        return k, 0
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"pid": str(p)})
                               for p, x, y in zip(d["pid"], d["lon"], d["lat"])])
    for attempt in range(5):
        try:
            res = STACK.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=30, tileScale=4).getInfo()
            break
        except Exception as e:                       # quota / transient: back off
            time.sleep(15 * (attempt + 1))
            err = e
    else:
        raise err
    rows = [ft["properties"] for ft in res["features"]]
    df = pd.DataFrame(rows)
    for c in COLS:                                   # points with no value come back without the key
        if c not in df:
            df[c] = float("nan")
    df[["pid"] + COLS].to_parquet(f, index=False)
    return k, len(rows)


def main():
    t0 = time.time()
    p = pd.read_parquet(paths.POINTS / "dem_points_b20.parquet", columns=["pid", "lon", "lat"])
    p = p.drop_duplicates("pid").reset_index(drop=True)
    h = hashlib.sha256(pd.util.hash_pandas_object(p, index=False).to_numpy().tobytes())
    h.update(f"COPERNICUS/DEM/GLO30|{COLS}|{BATCH}|r45|r495|scale30".encode())
    OUT = paths.POINTS / "dem_batches_b20" / h.hexdigest()[:16]
    OUT.mkdir(parents=True, exist_ok=True)
    chunks = [p.iloc[i:i + BATCH] for i in range(0, len(p), BATCH)]
    print(f"{len(p):,} points, {len(chunks)} batches", flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, k, c, OUT) for k, c in enumerate(chunks)])):
            k, n = fut.result()
            print(f"[{i + 1}/{len(chunks)}] batch {k}: {n} rows ({time.time() - t0:.0f}s)", flush=True)
    E = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("b*.parquet"))], ignore_index=True).drop_duplicates("pid")
    E["pid"] = E["pid"].astype(p["pid"].dtype)       # GEE returns strings; restore the input dtype
    E = p[["pid"]].merge(E, on="pid", how="left")
    E[COLS] = E[COLS].astype(float)
    E.to_parquet(paths.POINTS / "dem_cop30_b20.parquet", index=False)
    print(f"wrote {len(E):,} rows ({time.time() - t0:.0f}s)")
    print("missing share:\n", E[COLS].isna().mean().round(4).to_string())
    print(E[COLS].agg(["min", "median", "max"]).T.to_string())


if __name__ == "__main__":
    main()
