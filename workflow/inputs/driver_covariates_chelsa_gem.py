"""Replaces the climate and slope covariates of the driver analysis with CHELSA V2.1 climate and GEM-15 slope.

Covariates, for the 1 km cells of workflow/inputs/driver_covariates.py:
  map_mm    mean annual precipitation, CHELSA V2.1 bio12, 1981-2010 (30 arc-s; Karger et al. 2017, 2021), sampled at
            the cell centre (nearest 30 arc-s pixel, as WorldClim in driver_covariates.py). The South African window
            of the global COGs (https://os.zhdk.cloud.switch.ch/chelsav2/GLOBAL/climatologies/1981-2010/bio/) is
            read from data/points/chelsa_v21_sa/ (CHELSA is not on Earth Engine). Scale 0.1 (kg m-2 yr-1 = mm).
  mat_c     mean annual temperature, CHELSA V2.1 bio1 (scale 0.1, offset -273.15, giving deg C).
  slope_deg mean slope of the GEM-15 bare-earth terrain model (band dtm, 15 m; Batchu et al. 2026;
            projects/climate-and-sustainability/assets/gem-15_v1) over the 1 km cell (500 m buffer of the centre).
            Slope is computed per GEM-15 tile with ee.Terrain.slope at 15 m and then mosaicked.
nat_2km and fire_n are copied from the WorldClim/SRTM output of driver_covariates.py. The earlier WorldClim and SRTM
values stay in the columns map_mm_wc, mat_c_wc and slope_deg_srtm. Batches are resumable.

Inputs:  data/points/driver_covariates_worldclim_srtm.parquet (the output of driver_covariates.py, copied to this
         name), data/points/chelsa_v21_sa/CHELSA_{bio1,bio12}_1981-2010_V.2.1_SA.tif, Earth Engine GEM-15 asset
Outputs: data/points/driver_covariates.parquet (read by workflow/numbers/drivers.py);
         batches in data/points/driver_batches_gem15/
Run:     pixi run -e gee python workflow/inputs/driver_covariates_chelsa_gem.py [--test]
         (--test runs one batch only)
"""
import os
import concurrent.futures as cf
import time

import ee
import numpy as np
import pandas as pd
import rasterio

import paths
import shared

D = paths.POINTS
OLD = D / "driver_covariates_worldclim_srtm.parquet"
CH = D / "chelsa_v21_sa"
OUT = D / "driver_batches_gem15"
OUT.mkdir(parents=True, exist_ok=True)
BATCH = 2500


def chelsa(c):
    res = {}
    for v, col in (("bio12", "map_mm"), ("bio1", "mat_c")):
        with rasterio.open(CH / f"CHELSA_{v}_1981-2010_V.2.1_SA.tif") as s:
            a = s.read(1).astype(float) * s.scales[0] + s.offsets[0]
            r, q = rasterio.transform.rowcol(s.transform, c.lon.to_numpy(), c.lat.to_numpy())
            res[col] = a[np.asarray(r), np.asarray(q)]
    return pd.DataFrame(res, index=c.index)


def gem_slope():
    col = ee.ImageCollection("projects/climate-and-sustainability/assets/gem-15_v1").filterBounds(
        ee.Geometry.Rectangle([16, -35, 33, -22]))
    return col.map(lambda i: ee.Terrain.slope(i.select("dtm"))).mosaic().rename("v")


def batch(i, df, img):
    f = OUT / f"b{i:04d}.parquet"
    if f.exists():
        return 0
    cells = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(a), float(b)]).buffer(500), {"k": int(k)})
                                  for k, a, b in zip(df.index, df.lon, df.lat)])
    for a in range(6):
        try:
            r = img.reduceRegions(cells, ee.Reducer.mean().combine(ee.Reducer.count(), sharedInputs=True),
                                  scale=15, tileScale=8).getInfo()["features"]
            break
        except Exception as e:      # noqa: BLE001
            if a == 5:
                raise
            print(f"b{i} retry {a}: {str(e)[:120]}", flush=True)
            time.sleep(10 * (a + 1))
    p = {ft["properties"]["k"]: (ft["properties"].get("mean"), ft["properties"].get("count")) for ft in r}
    res = pd.DataFrame({"k": df.index})
    res["slope_deg"] = res.k.map(lambda k: p.get(k, (None, None))[0]).astype(float)
    res["gem_n"] = res.k.map(lambda k: p.get(k, (None, None))[1]).astype(float)
    res.to_parquet(f, index=False)
    return len(res)


def main(test=False):
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"), opt_url="https://earthengine-highvolume.googleapis.com")
    c = pd.read_parquet(OLD)
    img = gem_slope()
    jobs = [(i, c.iloc[s:s + BATCH]) for i, s in enumerate(range(0, len(c), BATCH))]
    if test:
        t0 = time.time()
        batch(0, jobs[0][1], img)
        print(f"one batch {time.time() - t0:.0f} s", pd.read_parquet(OUT / "b0000.parquet").describe(), flush=True)
        return
    t0, done = time.time(), 0
    with cf.ThreadPoolExecutor(8) as ex:
        for fu in cf.as_completed([ex.submit(batch, i, d, img) for i, d in jobs]):
            fu.result()
            done += 1
            if done % 5 == 0:
                print(f"[{done}/{len(jobs)}] {(time.time() - t0) / 60:.1f} min", flush=True)
    g = pd.concat([pd.read_parquet(f) for f in sorted(OUT.glob("b*.parquet"))]).set_index("k").sort_index()
    ch = chelsa(c)
    out = c.rename(columns={"map_mm": "map_mm_wc", "mat_c": "mat_c_wc", "slope_deg": "slope_deg_srtm"})
    out["map_mm"], out["mat_c"] = ch.map_mm, ch.mat_c
    out["slope_deg"], out["gem_n"] = g.slope_deg, g.gem_n
    out.to_parquet(D / "driver_covariates.parquet", index=False)
    print(out.describe().round(2).to_string(), flush=True)


if __name__ == "__main__":
    import sys
    main(test="--test" in sys.argv)
