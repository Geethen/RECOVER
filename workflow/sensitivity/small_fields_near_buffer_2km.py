"""Share of the filtered-out small old-field patches that lie within 3 km and 2 km of the retained old-field layer.

The old-field buffer is measured from the cleaned old-field layer; this check asks whether it also covers the small
patches that the cleaning removed.

Same as small_fields_near_buffer.py, plus the 2 km share. Same masks as inputs/oldfield_refill_tiles.py:
raw = abandoned_ag == 10; cleaned = connected patches >= 40 px (8-connected); filled = one-pixel closing of
cleaned (the old-field layer). small = raw and not filled.
Distance to the nearest filled pixel with fastDistanceTransform at 30 m (3 km = 100 px), computed per 1-degree
cell (a 4 km margin so edges see their neighbours), summed over South Africa.

Inputs: Earth Engine asset projects/ee-gsingh/assets/RECOVER/abandoned_ag, FAO GAUL 2015 level 0
Outputs: results/small_fields_near_buffer_2km.json
Run: pixi run -e gee python workflow/sensitivity/small_fields_near_buffer_2km.py
"""
import os

import paths
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee

OUT = paths.RESULTS / "small_fields_near_buffer_2km.json"  # also reports the 2 km share


def masks():
    raw = ee.Image("projects/ee-gsingh/assets/RECOVER/abandoned_ag").eq(10).selfMask()
    cc = raw.connectedPixelCount(maxSize=50, eightConnected=True)
    cleaned = raw.updateMask(cc.gte(40)).unmask(0)
    filled = cleaned.focal_max(radius=1, units="pixels").focal_min(radius=1, units="pixels")
    small = raw.unmask(0).eq(1).And(filled.neq(1))
    return filled, small


def one(cell):
    x, y = cell
    filled, small = masks()
    proj = ee.Projection("EPSG:4326").atScale(30)
    d2 = filled.eq(1).selfMask().unmask(0).fastDistanceTransform(110, "pixels", "squared_euclidean").reproject(proj)
    within = d2.lte(100 ** 2)
    img = ee.Image.cat([small.rename("small"), small.And(within).rename("near"), small.And(d2.lte((2000 / 30) ** 2)).rename("near2"),
                        filled.eq(1).rename("kept")]).reproject(proj)
    geom = ee.Geometry.Rectangle([x, y, x + 1, y + 1])
    for a in range(4):
        try:
            r = img.reduceRegion(ee.Reducer.sum(), geom, 30, crs="EPSG:4326", maxPixels=1e10, tileScale=8).getInfo()
            return {k: float(v or 0) for k, v in r.items()}
        except Exception as e:  # noqa: BLE001
            err = str(e)[:120]
    return {"error": err}


def main():
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"), opt_url="https://earthengine-highvolume.googleapis.com")
    sa = ee.FeatureCollection("FAO/GAUL/2015/level0").filter(ee.Filter.eq("ADM0_NAME", "South Africa")).geometry()
    cells = [(x, y) for x in range(16, 33) for y in range(-35, -22)
             if ee.Geometry.Rectangle([x, y, x + 1, y + 1]).intersects(sa, 100).getInfo()]
    with ThreadPoolExecutor(12) as ex:
        res = dict(zip(cells, ex.map(one, cells)))
    tot = {k: sum(r.get(k, 0) for r in res.values()) for k in ("small", "near", "near2", "kept")}
    out = {"cells": len(cells), "errors": [c for c, r in res.items() if "error" in r], **tot,
           "share_small_within_3km": tot["near"] / tot["small"] if tot["small"] else None,
           "share_small_within_2km": tot["near2"] / tot["small"] if tot["small"] else None,
           "small_ha": tot["small"] * 0.09, "kept_ha": tot["kept"] * 0.09}
    OUT.write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
