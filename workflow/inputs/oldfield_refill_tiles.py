"""Re-extracts the 50 km tiles that the first extraction of old-field pixels left empty.

workflow/inputs/gpp_height_series.py sampled the old-field mask per 50 km cell of a coveringGrid in EPSG:4326
(cell = 50000/111319.49 deg). Seven South African cells came back with no pixels although each holds 290-390 k mask
pixels (some were logged as failed, others failed without a message). Sampling a whole dense cell fails with
"Image.sample: Computed value is too large", however finely the result is split afterwards. This script therefore
samples each cell as SUB x SUB sub-rectangles. It uses the same stack as the original extraction (mask, GPP and
vegetation height 2000-2022, BII, SANLC 2022, ecoregion, lon/lat; dropNulls=True) and writes one parquet per
sub-rectangle, so a rerun resumes. Pixels on a shared edge can appear twice;
workflow/inputs/oldfield_refill_merge.py drops duplicate coordinates.

Inputs:  Earth Engine layers (old-field mask, GPP, vegetation height, BII, SANLC, ecoregions)
Outputs: data/external/abandoned_fill/<ix>_<iy>_<k>.parquet (same columns as
         abandoned_ag_gpp_2000_2022_SA.parquet)
Run:     pixi run -e gee python workflow/inputs/oldfield_refill_tiles.py
"""
import paths
import os
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import ee

OUT = paths.EXTERNAL / "abandoned_fill"
CELLS = [(62, -57), (64, -70), (66, -68), (66, -59), (66, -58), (67, -64), (68, -63)]
SUB = 10
S = 50000 / 111319.49079327357
YEARS = range(2000, 2023)


def stack():
    sa = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "South Africa")).geometry()
    img = ee.Image("projects/ee-gsingh/assets/RECOVER/abandoned_ag").eq(10).selfMask()
    cc = img.connectedPixelCount(maxSize=50, eightConnected=True)
    cleaned = img.updateMask(cc.gte(40)).unmask(0).rename("cleaned")
    filled = cleaned.focal_max(radius=1, units="pixels").focal_min(radius=1, units="pixels")
    gpp = ee.ImageCollection("projects/global-pasture-watch/assets/ggpp-30m/v1/ugpp_m")
    gpp_stack = ee.Image.cat([gpp.filter(ee.Filter.calendarRange(y, y, "year")).sum().rename(f"GPP_{y}") for y in YEARS])
    svh = ee.ImageCollection("projects/global-pasture-watch/assets/gsvh-30m/v1/short-veg-height_m")
    svh_stack = ee.Image.cat([svh.filter(ee.Filter.calendarRange(y, y, "year")).mosaic().multiply(0.1)
                              .rename(f"SVH_{y}") for y in YEARS])
    bii_col = ee.ImageCollection("projects/earthengine-legacy/assets/projects/sat-io/open-datasets/BII/BII_1km")
    bii_mask = ee.Image("projects/earthengine-legacy/assets/projects/sat-io/open-datasets/BII/BII_Mask")
    bands = ["Land Use", "Land Use Intensity", "BII All", "BII Amphibians", "BII Birds", "BII Forbs",
             "BII Graminoids", "BII Mammals", "BII All Plants", "BII Reptiles", "BII Trees", "BII All Vertebrates"]
    bii = bii_col.toBands().rename(bands)
    lc_mask = bii.select("Land Use").neq(2).And(bii.select("Land Use").neq(5))
    lui = bii.select("Land Use Intensity").updateMask(lc_mask)
    bii_p = bii.select("^BII.*").selfMask().addBands([bii.select("Land Use"), lui]).updateMask(bii_mask)
    sanlc = ee.Image("projects/ee-gsingh/assets/RECOVER/sanlc2022_7class").rename("sanlc_2022")
    eco = ee.FeatureCollection("RESOLVE/ECOREGIONS/2017").filterBounds(sa).reduceToImage(
        properties=["ECO_ID"], reducer=ee.Reducer.first()).rename("eco_id")
    st = ee.Image.cat([gpp_stack, svh_stack, bii_p, sanlc, eco, ee.Image.pixelLonLat()])
    return st.updateMask(filled.eq(1))


def one(img, ix, iy, k):
    f = OUT / f"{ix}_{iy}_{k}.parquet"
    if f.exists():
        return 0
    i, j, d = k // SUB, k % SUB, S / SUB
    x0, y0 = ix * S + i * d, iy * S + j * d
    geom = ee.Geometry.Rectangle([x0, y0, x0 + d, y0 + d])
    b = img.sample(region=geom, scale=30, projection="EPSG:4326", geometries=True, tileScale=4, dropNulls=True)
    b = b.map(lambda ft: ft.set("pixel_id", ft.get("system:index")))
    for a in range(5):
        try:
            df = ee.data.computeFeatures({"expression": b, "fileFormat": "PANDAS_DATAFRAME"})
            break
        except Exception as e:
            if a == 4:
                raise
            print(f"  retry {ix}_{iy}_{k}: {str(e)[:120]}", flush=True)
            time.sleep(5 * (a + 1))
    if "pixel_id" in df:                                   # an empty sub-rectangle returns no columns
        df["pixel_id"] = f"{ix}_{iy}_{k}_" + df["pixel_id"].astype(str)
    df.to_parquet(f.with_suffix(".tmp"), index=False)
    f.with_suffix(".tmp").replace(f)
    return len(df)


def main():
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"), opt_url="https://earthengine-highvolume.googleapis.com")
    OUT.mkdir(parents=True, exist_ok=True)
    img = stack()
    jobs = [(ix, iy, k) for ix, iy in CELLS for k in range(SUB * SUB)]
    t0, n, done, bad = time.time(), 0, 0, []
    with ThreadPoolExecutor(16) as ex:
        fut = {ex.submit(one, img, *j): j for j in jobs}
        for f in as_completed(fut):
            done += 1
            try:
                n += f.result()
            except Exception as e:
                bad.append(fut[f])
                print(f"  FAILED {fut[f]}: {str(e)[:120]}", flush=True)
            if done % 50 == 0:
                print(f"[{done}/{len(jobs)}] {n:,} px ({(time.time() - t0) / 60:.1f} min)", flush=True)
    print(f"done: {n:,} new px, {len(bad)} failed splits {bad}", flush=True)


if __name__ == "__main__":
    main()
