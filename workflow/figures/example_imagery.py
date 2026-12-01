"""Imagery for the worked-example figure (figures/fig_example_sites.py): dated very-high-resolution Esri World Imagery
Wayback chips (figures/wayback.py) and Landsat 5 true-colour composites, on one Web Mercator square per site so that
every tile has the same extent.

  Landsat 5 C2 L2, median of all scenes with < 30% cloud cover in a three-year window (QA cloud and shadow masked),
  bands 3-2-1, reflectance 0-0.18; 30 m, so the old field shows as a shape, not as vegetation.
  Wayback: the capture date and sensor come from the Wayback metadata service at zoom 17 (not the release date).

Needs earthengine-api (Earth Engine project from env EE_PROJECT, default ee-gsingh) and internet access.
Inputs: Earth Engine (Landsat 5), Esri Wayback tile service
Outputs: data/points/example_imagery/<site>_<source>_<date>.png and index.json
Run: pixi run -e gee python workflow/figures/example_imagery.py
"""
import paths
import os
import io
import json
import math
import sys
from pathlib import Path

import ee
import requests
from PIL import Image

import wayback as wf  # noqa: E402

OUT = paths.POINTS / "example_imagery"
HALF_M = 450.0                      # half-width of the square on the ground (m)
SITES = {   # centre of the 300 m example block (picked from the 2022/2025 classes, checked on the imagery)
    "recovered": {"lon": 25.279572, "lat": -33.834384, "wayback": ["2010-09-28", "2024-02-20"]},
    "degraded": {"lon": 26.284885, "lat": -33.447242, "wayback": ["2010-07-30", "2023-03-22"]},
}
LANDSAT = (1989, 2000)              # centre year of the three-year window
R = 6378137.0


def merc_square(lon, lat, half_m):
    """Square of half-width `half_m` ground metres around the point, in EPSG:3857 metres."""
    x = math.radians(lon) * R
    y = math.log(math.tan(math.pi / 4 + math.radians(lat) / 2)) * R
    h = half_m / math.cos(math.radians(lat))
    return x - h, y - h, x + h, y + h


def landsat(lon, lat, year):
    def sc(i):
        m = i.select("QA_PIXEL").bitwiseAnd(0b11000).eq(0)
        return i.select(["SR_B3", "SR_B2", "SR_B1"]).multiply(0.0000275).add(-0.2).updateMask(m)
    img = (ee.ImageCollection("LANDSAT/LT05/C02/T1_L2").filterDate(f"{year - 1}-01-01", f"{year + 1}-12-31")
           .filter(ee.Filter.lt("CLOUD_COVER", 30)).map(sc).median())
    x0, y0, x1, y1 = merc_square(lon, lat, HALF_M)
    reg = ee.Geometry.Rectangle([x0, y0, x1, y1], proj="EPSG:3857", geodesic=False)
    url = img.visualize(min=0.0, max=0.18, gamma=1.2).getThumbURL(
        {"region": reg, "crs": "EPSG:3857", "dimensions": 300, "format": "png"})
    return Image.open(io.BytesIO(requests.get(url, timeout=120).content)).convert("RGB")


def main():
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"))
    OUT.mkdir(parents=True, exist_ok=True)
    index = {"half_m": HALF_M, "sites": {}}
    for site, s in SITES.items():
        tiles = []
        for y in LANDSAT:
            f = OUT / f"{site}_landsat_{y}.png"
            landsat(s["lon"], s["lat"], y).save(f)
            tiles.append({"file": f.name, "source": "Landsat 5", "date": f"{y - 1}–{y + 1}", "res_m": 30})
        caps = {str(c["src_date"]): c for c in wf.distinct_captures(s["lon"], s["lat"], 17)}
        for d in s["wayback"]:
            c = caps[d]
            f = OUT / f"{site}_wayback_{d}.png"
            wf.chip(c, s["lon"], s["lat"], half_size_m=HALF_M, zoom=17, out_png=str(f))
            tiles.append({"file": f.name, "source": f"Esri Wayback ({c['provider']})", "date": d,
                          "res_m": c["resolution_m"], "release": c["title"]})
        index["sites"][site] = {**s, "tiles": tiles}
        print(site, [t["date"] for t in tiles], flush=True)
    (OUT / "index.json").write_text(json.dumps(index, indent=1))


if __name__ == "__main__":
    main()
