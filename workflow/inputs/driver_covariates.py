"""Samples landscape and climate covariates for the 1 km cells that hold old fields, for the post-hoc driver analysis.

The degree of regeneration (DoR) is estimated first and explained afterwards with variables that are not part of it:
  nat_2km   share of SANLC 2022 natural land (class 1) within 2 km of the cell centre; seed sources and landscape
            context (old fields themselves are mostly class 2, secondary natural)
  map_mm    mean annual precipitation, WorldClim V1 bio12 (1 km)
  mat_c     mean annual temperature, WorldClim V1 bio01 / 10
  fire_n    number of years 2001-2022 with a MODIS MCD64A1 burn in the cell (500 m, maximum over the 1 km cell)
  slope_deg mean SRTM slope in the cell (marginal; steeper fields were often abandoned first)
Cells are the 1 km cells (cell_x, cell_y = floor(x / 1000), floor(y / 1000) in the bioregion raster CRS) of every
old-field pixel. Values are sampled with reduceRegions in batches of 5,000; the script is resumable per batch.

The climate and slope columns of this output are replaced by workflow/inputs/driver_covariates_chelsa_gem.py
(CHELSA V2.1 and GEM-15). That script reads this output from data/points/driver_covariates_worldclim_srtm.parquet, so
copy the result to that name before running it. Running this script again overwrites
data/points/driver_covariates.parquet, so run driver_covariates_chelsa_gem.py afterwards.

Inputs:  data/extracted/aef/abandoned/points.parquet, data/external/bioregions_30m.tif, Earth Engine layers
Outputs: data/points/driver_covariates.parquet; batches in data/points/driver_batches/
Run:     pixi run -e gee python workflow/inputs/driver_covariates.py
"""
import os
import concurrent.futures as cf
import time

import ee
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

import paths
import shared

OUT = paths.POINTS / "driver_batches"
OUT.mkdir(parents=True, exist_ok=True)
BATCH, CELL = 5000, 1000.0


def stack():
    sanlc = ee.Image("projects/ee-gsingh/assets/RECOVER/sanlc2022_7class")
    nat = sanlc.eq(1).unmask(0).reduceNeighborhood(ee.Reducer.mean(), ee.Kernel.circle(2000, "meters"))
    wc = ee.Image("WORLDCLIM/V1/BIO")
    burn = ee.ImageCollection("MODIS/061/MCD64A1").filterDate("2001-01-01", "2023-01-01").select("BurnDate")
    yrs = ee.ImageCollection([burn.filterDate(f"{y}-01-01", f"{y + 1}-01-01").max().gt(0).unmask(0).rename("b")
                              for y in range(2001, 2023)]).sum()
    slope = ee.Terrain.slope(ee.Image("USGS/SRTMGL1_003"))
    return {"nat_2km": (nat.rename("v"), 90, ee.Reducer.first()),
            "map_mm": (wc.select("bio12").rename("v"), 1000, ee.Reducer.first()),
            "mat_c": (wc.select("bio01").divide(10).rename("v"), 1000, ee.Reducer.first()),
            "fire_n": (yrs.rename("v"), 500, ee.Reducer.max()),
            "slope_deg": (slope.rename("v"), 90, ee.Reducer.mean())}


def batch(i, df, layers):
    f = OUT / f"b{i:04d}.parquet"
    if f.exists():
        return 0
    pts = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]), {"k": int(k)})
                                for k, a, b in zip(df.index, df.lon, df.lat)])
    cells = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]).buffer(500), {"k": int(k)})
                                  for k, a, b in zip(df.index, df.lon, df.lat)])
    res = pd.DataFrame({"k": df.index})
    for name, (img, scale, red) in layers.items():
        fc = cells if name in ("fire_n", "slope_deg") else pts
        for a in range(5):
            try:
                r = img.reduceRegions(fc, red, scale=scale, tileScale=4).getInfo()["features"]
                break
            except Exception as e:      # noqa: BLE001
                if a == 4:
                    raise
                time.sleep(5 * (a + 1))
        v = {ft["properties"]["k"]: ft["properties"].get("first", ft["properties"].get("max", ft["properties"].get("mean")))
             for ft in r}
        res[name] = res.k.map(v).astype(float)
    res.to_parquet(f, index=False)
    return len(res)


def main():
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"), opt_url="https://earthengine-highvolume.googleapis.com")
    P = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet", columns=["x", "y"])
    c = pd.DataFrame({"cell_x": np.floor(P.x.to_numpy() / CELL).astype(np.int64),
                      "cell_y": np.floor(P.y.to_numpy() / CELL).astype(np.int64)}).drop_duplicates().reset_index(drop=True)
    del P
    with rasterio.open(paths.EXTERNAL / "bioregions_30m.tif") as s:
        crs = s.crs
    lon, lat = Transformer.from_crs(crs, 4326, always_xy=True).transform((c.cell_x + 0.5) * CELL, (c.cell_y + 0.5) * CELL)
    c["lon"], c["lat"] = lon, lat
    print(f"{len(c):,} cells", flush=True)
    layers = stack()
    jobs = [(i, c.iloc[s:s + BATCH]) for i, s in enumerate(range(0, len(c), BATCH))]
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(6) as ex:
        for fu in cf.as_completed([ex.submit(batch, i, d, layers) for i, d in jobs]):
            fu.result()
            done += 1
            if done % 5 == 0:
                print(f"[{done}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    res = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("b*.parquet"))]).set_index("k").sort_index()
    out = c.join(res)
    out.to_parquet(paths.POINTS / "driver_covariates.parquet", index=False)
    print(out.describe().round(2).to_string(), flush=True)


if __name__ == "__main__":
    main()
