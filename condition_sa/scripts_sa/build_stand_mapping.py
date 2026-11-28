#!/usr/bin/env python
"""Map unlabelled (abandoned-field) SA stands to the existing 30 m result points.

Superseded the first pass (join on recovery_scores_bio30.parquet's own
`pixel_id`) after the compare/baseline agent found that `pixel_id` in
recovery_scores_*.parquet is NOT unique nationally (same id recurs at 100+
locations) -- so a `pixel_id`-only join is unsafe in general, even though it
happened to be unique within our own AOI subset. Joining instead against
condition_sa/compare/baseline_existing.parquet, which that agent already
deduplicated on (latitude, longitude) to 73,483 unique 30 m AOI pixels, and
keying the output on (stand_id, latitude, longitude) rather than on pixel_id
alone, avoids the ambiguity at the source rather than trusting it not to bite
downstream.

Output: condition_sa/data/stand_pixelid_mapping.parquet
    stand_id, latitude, longitude, pixel_id (kept for provenance / human
    cross-reference only -- NOT a safe join key on its own)

Run:  ~/.pixi/envs/geo/python.exe condition_sa/scripts_sa/build_stand_mapping.py
"""
from __future__ import annotations

import geopandas as gpd
import pandas as pd

DATA = r"C:/Users/geethen.singh/projects/postdoc2/code/condition_sa/data"
GPKG = f"{DATA}/sa_stands.gpkg"
BASELINE = r"C:/Users/geethen.singh/projects/postdoc2/code/condition_sa/compare/baseline_existing.parquet"
OUT = f"{DATA}/stand_pixelid_mapping.parquet"
UTM35S = "EPSG:32735"
WGS84 = "EPSG:4326"


def main() -> None:
    stands = gpd.read_file(GPKG, layer="sa_stands")
    unlab = stands[stands["role_hint"] == "unlabelled"][["stand_id", "geometry"]]
    print(f"{len(unlab)} unlabelled stands")

    base = pd.read_parquet(BASELINE, columns=["pixel_id", "latitude", "longitude"])
    print(f"{len(base):,} baseline_existing rows "
          f"({base[['latitude', 'longitude']].drop_duplicates().shape[0]:,} unique lat/lon)")
    pts = gpd.GeoDataFrame(
        base, geometry=gpd.points_from_xy(base["longitude"], base["latitude"]), crs=WGS84
    ).to_crs(unlab.crs)

    joined = gpd.sjoin(pts, unlab, how="inner", predicate="within")
    out = joined[["stand_id", "latitude", "longitude", "pixel_id"]].reset_index(drop=True)
    dup_key = out.duplicated(subset=["stand_id", "latitude", "longitude"]).sum()
    assert dup_key == 0, f"{dup_key} duplicate (stand_id, lat, lon) rows -- investigate"

    n_stands_hit = out["stand_id"].nunique()
    print(f"{len(out):,} baseline pixels fall inside {n_stands_hit} of {len(unlab)} "
          "unlabelled stands (joined on geometry, keyed on lat/lon -- pixel_id is "
          "carried for provenance only, not as a join key)")
    out.to_parquet(OUT, index=False)
    print(f"-> {OUT}")


if __name__ == "__main__":
    main()
