"""Samples the natural-land criteria 1-3 at the 240 m grid points (pid ras_*).

Grid points in bioregions 15, 23, 68, 73, 76 and 77 get their role from SANLC 2022 alone
(workflow/inputs/sample_round_raster_candidates.py). All other points also need the `natural` flag:
(SBTN natural lands 2020 OR natural forest 2020 >= 0.52) AND gHM 2022 <= 0.1 AND BII All >= 0.7.
This script samples the same layers at every grid point (nearest pixel at 30 m), so that the flag can be applied to
them as well. The natural_criteria_all.py script reuses its sampling function. The `natural` column written here
compares the raw natural-forest band B0 (probability x 250) with 0.52; the corrected rule (B0 >= 130) is in
natural_criteria_all.py.

Inputs:  data/points/national_points_v3.parquet, Earth Engine layers
Outputs: data/extracted/grid_natural_flags.parquet (pid, sbtn, nf, ghm, bii, natural)
Run:     pixi run -e gee python workflow/inputs/natural_criteria_grid.py
"""
import paths
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import pandas as pd

PTS = paths.POINTS / "national_points_v3.parquet"
OUT = paths.EXTRACTED / "grid_natural_flags.parquet"
CHUNK = 2000


def stack():
    sbtn = ee.Image("WRI/SBTN/naturalLands/v1_1/2020").select("natural").rename("sbtn")
    ghm = ee.ImageCollection("projects/sat-io/open-datasets/GHM/HM_2022_90M") \
        .filterBounds(ee.Geometry.Rectangle([16, -35, 33, -22])).map(lambda i: i.select([0], ["ghm"])).mosaic()
    bii_col = ee.ImageCollection("projects/earthengine-legacy/assets/projects/sat-io/open-datasets/BII/BII_1km")
    bii_mask = ee.Image("projects/earthengine-legacy/assets/projects/sat-io/open-datasets/BII/BII_Mask")
    names = ["Land Use", "Land Use Intensity", "BII All", "BII Amphibians", "BII Birds", "BII Forbs",
             "BII Graminoids", "BII Mammals", "BII All Plants", "BII Reptiles", "BII Trees", "BII All Vertebrates"]
    bii = bii_col.toBands().rename(names).select("BII All").updateMask(bii_mask).rename("bii")
    nf = ee.ImageCollection("projects/nature-trace/assets/forest_typology/natural_forest_2020_v1_0_collection") \
        .mosaic().select("B0").rename("nf")
    return ee.Image.cat([sbtn, nf, ghm, bii])


def one(df):
    fc = ee.FeatureCollection([ee.Feature(ee.Geometry.Point([float(r.lon), float(r.lat)]), {"pid": r.pid})
                               for r in df.itertuples()])
    for _ in range(5):
        try:
            got = stack().reduceRegions(fc, ee.Reducer.first(), scale=30, crs="EPSG:4326", tileScale=4).getInfo()
            return [{"pid": f["properties"]["pid"], **{k: f["properties"].get(k) for k in ("sbtn", "nf", "ghm", "bii")}}
                    for f in got["features"]]
        except Exception as e:  # noqa: BLE001
            err = str(e)[:150]
    print("FAILED chunk", df.pid.iloc[0], err, flush=True)
    return []


def main():
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"), opt_url="https://earthengine-highvolume.googleapis.com")
    P = pd.read_parquet(PTS, columns=["pid", "role", "bioregion_id", "lon", "lat"])
    P = P[P.pid.astype(str).str.startswith("ras")].reset_index(drop=True)
    print(len(P), "grid points", flush=True)
    chunks = [P.iloc[i:i + CHUNK] for i in range(0, len(P), CHUNK)]
    rows = []
    with ThreadPoolExecutor(8) as ex:
        for i, r in enumerate(ex.map(one, chunks)):
            rows += r
            print(f"chunk {i + 1}/{len(chunks)}", flush=True)
    D = pd.DataFrame(rows)
    for c in ("sbtn", "nf", "ghm", "bii"):
        D[c] = pd.to_numeric(D[c], errors="coerce")
    D["natural"] = (((D.sbtn == 1) | (D.nf >= 0.52)) & (D.ghm <= 0.1) & (D.bii >= 0.7)).astype(int)
    D.to_parquet(OUT, index=False)
    M = P.merge(D, on="pid")
    print(M.assign(c1=(M.sbtn == 1) | (M.nf >= .52), c2=M.ghm <= .1, c3=M.bii >= .7)
          .groupby(["bioregion_id", "role"])[["c1", "c2", "c3", "natural"]].mean().round(3).to_string())
    print("missing", len(P) - len(D))


if __name__ == "__main__":
    main()
