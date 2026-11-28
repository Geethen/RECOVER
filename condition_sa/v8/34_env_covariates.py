"""Environmental covariates for HCAS-style benchmarking (35_hcas.py), sampled from Google Earth Engine.

HCAS selects benchmarks by *predicted* remote-sensing signal, i.e. what a site should look like given its
environment. That needs environment layers, which the v8 data do not carry. Sampled here at every v3
national point, every thicket-scope point (expert test points, RF plots, national points in thicket blocks):
  climate  WORLDCLIM/V1/BIO bio01..bio19 (1 km)
  terrain  USGS/SRTMGL1_003 elevation, slope (deg), and a 990 m topographic position (elev - focal mean)
  soil     SoilGrids 0-5 cm mean: clay, sand, pH(H2O), SOC, bulk density
Sampled with reduceRegions(first) at 90 m, in batches of 4,000 points, 8 requests in flight.
Output: v8/data/env_covariates.parquet (pid + covariates). Resumable per batch (v8/data/env_batches/).
Run with an environment that has earthengine-api (not the pixi env):  <python> v8/34_env_covariates.py
"""
import os
import concurrent.futures as cf
import time
from pathlib import Path

import ee
import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
OUT = HERE / "data" / "env_batches"
OUT.mkdir(parents=True, exist_ok=True)
BATCH = 4000

ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"))
bio = ee.Image("WORLDCLIM/V1/BIO")
dem = ee.Image("USGS/SRTMGL1_003").select("elevation")
slope = ee.Terrain.slope(dem).rename("slope")
tpi = dem.subtract(dem.focalMean(radius=495, units="meters")).rename("tpi990")
soil = ee.Image.cat([
    ee.Image("projects/soilgrids-isric/clay_mean").select("clay_0-5cm_mean").rename("clay"),
    ee.Image("projects/soilgrids-isric/sand_mean").select("sand_0-5cm_mean").rename("sand"),
    ee.Image("projects/soilgrids-isric/phh2o_mean").select("phh2o_0-5cm_mean").rename("ph"),
    ee.Image("projects/soilgrids-isric/soc_mean").select("soc_0-5cm_mean").rename("soc"),
    ee.Image("projects/soilgrids-isric/bdod_mean").select("bdod_0-5cm_mean").rename("bdod"),
])
STACK = ee.Image.cat([bio, dem, slope, tpi, soil]).toFloat()


def points():
    v3 = pd.read_parquet(HERE / "data" / "national_points_v3.parquet", columns=["pid", "lon", "lat"])
    th = pd.read_parquet(HERE.parent / "national" / "data" / "aef" / "thicket" / "meta.parquet", columns=["pid", "lon", "lat"])
    p = pd.concat([v3, th], ignore_index=True).drop_duplicates("pid").dropna().reset_index(drop=True)
    return p


def one(k, d):
    f = OUT / f"b{k:04d}.parquet"
    if f.exists():
        return k, 0
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(x), float(y)]), {"pid": str(p)})
                               for p, x, y in zip(d["pid"], d["lon"], d["lat"])])
    for attempt in range(5):
        try:
            res = STACK.reduceRegions(collection=fc, reducer=ee.Reducer.first(), scale=90, tileScale=4).getInfo()
            break
        except Exception as e:                       # quota / transient: back off
            time.sleep(15 * (attempt + 1))
            err = e
    else:
        raise err
    rows = [ft["properties"] for ft in res["features"]]
    pd.DataFrame(rows).to_parquet(f, index=False)
    return k, len(rows)


def main():
    t0 = time.time()
    p = points()
    chunks = [p.iloc[i:i + BATCH] for i in range(0, len(p), BATCH)]
    print(f"{len(p):,} points, {len(chunks)} batches", flush=True)
    with cf.ThreadPoolExecutor(8) as ex:
        for i, fut in enumerate(cf.as_completed([ex.submit(one, k, c) for k, c in enumerate(chunks)])):
            k, n = fut.result()
            if i % 10 == 0:
                print(f"[{i + 1}/{len(chunks)}] batch {k}: {n} rows ({time.time() - t0:.0f}s)", flush=True)
    E = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("b*.parquet"))], ignore_index=True)
    E = E.drop_duplicates("pid")
    E.to_parquet(HERE / "data" / "env_covariates.parquet", index=False)
    print(f"wrote {len(E):,} rows, {E.shape[1] - 1} covariates; missing share per column max "
          f"{E.drop(columns='pid').isna().mean().max():.3f} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
