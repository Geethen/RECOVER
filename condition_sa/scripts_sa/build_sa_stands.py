#!/usr/bin/env python
"""Build condition_sa/data/sa_stands.gpkg -- the SA analogue of skog_kartlegginger.gpkg.

Maps the Norway condition/deploy pipeline's stand roles onto South African
abandoned-agricultural-land inputs for the Eastern Cape pilot AOI
(lat -32.5..-32.0, lon 28.5..29.0), bioregion_id 30 ("bio30", the single
forest type this deployment scores):

  unlabelled (abandoned fields)
      connected components of secondary-natural land (sec_nat_1990rc.tif,
      value 10 -- NOT 2; inspected and confirmed below) intersected with
      bioregion 30, inside the tight AOI. Real stand footprints so they can
      be joined back to the existing recovery_scores_bio30.parquet points.

  good (tilstand = "god")
      natural reference points (ref_samples_eco*.parquet, natural==1,
      bioregion_id==30), inside the AOI buffered by 50 km so the local
      donor pool (nearest 32 within 50 km) is not edge-starved. Represented
      as 90 m squares (not bare points) so every stand has enough AlphaEarth
      10 m pixels for a stand-level score and an interior (>=20 m from edge)
      pixel -- a 30 m cell has none. survey_year = 2022 (NLC 2022 epoch).

  bad (tilstand = "dårlig", for threshold fitting / AUC only)
      currently cultivated fields (nlc2022_7class.tif, value 5) intersected
      with bioregion 30, inside the tight AOI. Thinned to a spatially spread
      sample (snap to a 300 m grid, >=1 per occupied cell, then random cap)
      and represented the same way as good stands: 90 m squares.

Reuses the Norway `tilstand` vocabulary ("god"/"dårlig") unchanged as a
controlled-vocabulary key -- condition.refs.TILSTAND_ROLE is not touched.
`moderat` (holdout) does not exist in this pilot and is simply absent.

Also writes:
  data/stand_pixelid_mapping.parquet   unlabelled stand_id -> existing
                                        recovery_scores_bio30.parquet pixel_id
                                        (point-in-polygon), for later
                                        comparison by another agent.
  data/sa_stands_build_report.json     counts and areas, for CHANGES_SA.md

Run:  ~/.pixi/envs/geo/python.exe condition_sa/scripts_sa/build_sa_stands.py
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
import shapely
from rasterio.features import shapes
from rasterio.warp import Resampling, reproject, transform_bounds
from rasterio.windows import from_bounds

# ---------------------------------------------------------------------------
POSTDOC2 = Path(r"C:/Users/geethen.singh/projects/postdoc2")
SEC_NAT = POSTDOC2 / "data" / "sec_nat_1990rc.tif"
BIOREGIONS = POSTDOC2 / "data" / "bioregions_30m.tif"
NLC2022 = POSTDOC2 / "code" / "condition_sa" / "data" / "raw_sa" / "nlc2022_7class.tif"
RECOVERY_BIO30 = POSTDOC2 / "code" / "data" / "recovery_scores_bio30.parquet"
REF_SAMPLES_GLOB = str(POSTDOC2 / "code" / "data" / "ref_samples_eco*.parquet")

OUT_DIR = POSTDOC2 / "code" / "condition_sa" / "data"
OUT_GPKG = OUT_DIR / "sa_stands.gpkg"
OUT_MAPPING = OUT_DIR / "stand_pixelid_mapping.parquet"
OUT_REPORT = OUT_DIR / "sa_stands_build_report.json"

AOI_WGS84 = (28.5, -32.5, 29.0, -32.0)  # minx, miny, maxx, maxy
BIOREGION_ID = 30
BUFFER_M = 50_000.0          # good-stand search radius beyond the tight AOI
SQUARE_HALF_M = 45.0         # 90 m squares for point-like good/bad stands
MIN_UNLAB_AREA_M2 = 5_000.0  # 0.5 ha
BAD_GRID_M = 300.0           # spatial-thinning cell size for cropland samples
BAD_CAP = 400                # cap on bad (cultivated) stands
UTM35S = "EPSG:32735"
WGS84 = "EPSG:4326"
SEED = 42


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def square(x: float, y: float, half: float = SQUARE_HALF_M):
    return shapely.geometry.box(x - half, y - half, x + half, y + half)


# ---------------------------------------------------------------------------
def build_unlabelled() -> gpd.GeoDataFrame:
    """Connected components of secondary-natural (abandoned) land, bio30, in the AOI."""
    log("unlabelled: reading sec_nat_1990rc.tif + bioregions_30m.tif over the AOI")
    with rasterio.open(SEC_NAT) as sn:
        b = transform_bounds(WGS84, sn.crs, *AOI_WGS84, densify_pts=21)
        win = from_bounds(*b, transform=sn.transform).round_offsets().round_lengths()
        sn_arr = sn.read(1, window=win)
        sn_transform = sn.window_transform(win)
        sn_crs = sn.crs

    vals, counts = np.unique(sn_arr, return_counts=True)
    log(f"  sec_nat_1990rc values in AOI window: {dict(zip(vals.tolist(), counts.tolist()))}")
    # Inspected: this raster is effectively binary (0 / 10, plus -128 nodata),
    # not the 7-class scheme in metadata_nlc_7class.txt -- "10" is secondary
    # natural / abandoned-since-1990 land. Confirmed against the file's own
    # PAM histogram (two bins only, at ~0 and ~10) before this script was
    # written; asserted here so a different input silently doesn't fall
    # through into an all-zero mask.
    assert 10 in vals, f"expected value 10 (secondary natural) in {SEC_NAT}, got {vals}"

    with rasterio.open(BIOREGIONS) as br:
        dst = np.zeros(sn_arr.shape, dtype=br.dtypes[0])
        reproject(source=rasterio.band(br, 1), destination=dst,
                  src_transform=br.transform, src_crs=br.crs,
                  dst_transform=sn_transform, dst_crs=sn_crs,
                  resampling=Resampling.nearest)

    mask = (sn_arr == 10) & (dst == BIOREGION_ID)
    log(f"  abandoned&bio30 mask: {int(mask.sum()):,} px = {mask.sum() * 900 / 1e4:.1f} ha")

    polys, vals_out = [], []
    for geom, val in shapes(mask.astype("uint8"), mask=mask, transform=sn_transform,
                           connectivity=8):
        if val == 1:
            polys.append(shapely.geometry.shape(geom))
    gdf = gpd.GeoDataFrame({"geometry": polys}, crs=sn_crs)
    gdf["area_m2"] = gdf.geometry.area
    n_all = len(gdf)
    gdf = gdf[gdf["area_m2"] >= MIN_UNLAB_AREA_M2].reset_index(drop=True)
    log(f"  {n_all} connected components -> {len(gdf)} kept (>= {MIN_UNLAB_AREA_M2/1e4:g} ha)")

    CAP = 3000
    if len(gdf) > CAP:
        rng = np.random.default_rng(SEED)
        keep = rng.choice(len(gdf), CAP, replace=False)
        gdf = gdf.iloc[np.sort(keep)].reset_index(drop=True)
        log(f"  capped to {CAP} stands (random subsample, seed={SEED})")

    gdf["stand_id"] = [f"unlab_{i:05d}" for i in range(len(gdf))]
    gdf["tilstand"] = None
    gdf["year"] = 2022
    gdf["role_hint"] = "unlabelled"
    gdf = gdf.to_crs(UTM35S)
    return gdf[["stand_id", "tilstand", "year", "role_hint", "geometry"]]


def build_bad() -> gpd.GeoDataFrame:
    """Cultivated fields (NLC2022 class 5), bio30, in the AOI -- spread-out sample."""
    log("bad: reading nlc2022_7class.tif + bioregions_30m.tif over the AOI")
    with rasterio.open(NLC2022) as nlc:
        b = transform_bounds(WGS84, nlc.crs, *AOI_WGS84, densify_pts=21)
        win = from_bounds(*b, transform=nlc.transform).round_offsets().round_lengths()
        nlc_arr = nlc.read(1, window=win)
        nlc_transform = nlc.window_transform(win)
        nlc_crs = nlc.crs

    with rasterio.open(BIOREGIONS) as br:
        dst = np.zeros(nlc_arr.shape, dtype=br.dtypes[0])
        reproject(source=rasterio.band(br, 1), destination=dst,
                  src_transform=br.transform, src_crs=br.crs,
                  dst_transform=nlc_transform, dst_crs=nlc_crs,
                  resampling=Resampling.nearest)

    crop_mask = (nlc_arr == 5) & (dst == BIOREGION_ID)
    log(f"  cropland&bio30 mask: {int(crop_mask.sum()):,} px "
        f"= {crop_mask.sum() * 400 / 1e4:.1f} ha (20 m NLC pixels)")

    rows, cols = np.nonzero(crop_mask)
    xs, ys = rasterio.transform.xy(nlc_transform, rows, cols)
    xs, ys = np.asarray(xs), np.asarray(ys)

    # Spatially thin: snap to a coarse grid, one random candidate per occupied
    # cell, so the sample spreads across the AOI rather than clustering in
    # whichever field happens to have the most pixels.
    rng = np.random.default_rng(SEED)
    order = rng.permutation(len(xs))
    xs, ys = xs[order], ys[order]
    gx = np.floor(xs / BAD_GRID_M).astype(np.int64)
    gy = np.floor(ys / BAD_GRID_M).astype(np.int64)
    key = gx.astype(str) + "_" + gy.astype(str)
    _, first_idx = np.unique(key, return_index=True)
    xs, ys = xs[first_idx], ys[first_idx]
    log(f"  {len(xs):,} candidates after {BAD_GRID_M:g} m grid-thinning")

    if len(xs) > BAD_CAP:
        pick = rng.choice(len(xs), BAD_CAP, replace=False)
        xs, ys = xs[pick], ys[pick]
    log(f"  {len(xs)} bad (cultivated) stands kept (cap={BAD_CAP})")

    geoms = [square(x, y) for x, y in zip(xs, ys)]
    gdf = gpd.GeoDataFrame({"geometry": geoms}, crs=nlc_crs)
    gdf["stand_id"] = [f"bad_{i:05d}" for i in range(len(gdf))]
    gdf["tilstand"] = "dårlig"
    gdf["year"] = 2022
    gdf["role_hint"] = "bad"
    gdf = gdf.to_crs(UTM35S)
    return gdf[["stand_id", "tilstand", "year", "role_hint", "geometry"]]


def build_good() -> gpd.GeoDataFrame:
    """Natural reference points (ref_samples_eco*.parquet), bio30, buffered AOI."""
    import duckdb

    log("good: querying ref_samples_eco*.parquet for natural==1, bioregion_id==30")
    # Coarse bbox pre-filter matching the 50 km buffer generously (~0.6 deg);
    # the exact buffer polygon test happens below.
    con = duckdb.connect()
    q = f"""
        SELECT eco_id, latitude, longitude, cell_index
        FROM read_parquet('{REF_SAMPLES_GLOB}', union_by_name=True)
        WHERE bioregion_id = {BIOREGION_ID} AND "natural" = 1
          AND latitude BETWEEN -33.1 AND -31.4
          AND longitude BETWEEN 27.8 AND 29.7
    """
    df = con.execute(q).df()
    log(f"  {len(df):,} candidate natural points in the coarse bbox")
    df = df.drop_duplicates(subset=["latitude", "longitude"]).reset_index(drop=True)
    log(f"  {len(df):,} after exact-duplicate-coordinate removal")

    pts = gpd.GeoDataFrame(
        df, geometry=gpd.points_from_xy(df["longitude"], df["latitude"]), crs=WGS84
    ).to_crs(UTM35S)

    aoi_utm = gpd.GeoSeries([shapely.geometry.box(*AOI_WGS84)], crs=WGS84).to_crs(UTM35S).iloc[0]
    buffer_poly = aoi_utm.buffer(BUFFER_M)
    inside = pts.geometry.within(buffer_poly)
    pts = pts[inside].reset_index(drop=True)
    log(f"  {len(pts):,} within the tight AOI + {BUFFER_M/1000:g} km buffer")

    pts["geometry"] = [square(p.x, p.y) for p in pts.geometry]
    pts["stand_id"] = [f"good_{i:05d}" for i in range(len(pts))]
    pts["tilstand"] = "god"
    pts["year"] = 2022
    pts["role_hint"] = "good"
    return pts[["stand_id", "tilstand", "year", "role_hint", "geometry"]]


def build_mapping(unlab: gpd.GeoDataFrame) -> pd.DataFrame:
    """Which existing recovery_scores_bio30.parquet pixel_ids fall in each unlabelled stand."""
    log("mapping: joining unlabelled stands to recovery_scores_bio30.parquet pixels")
    rec = pd.read_parquet(RECOVERY_BIO30, columns=["pixel_id", "latitude", "longitude"])
    pts = gpd.GeoDataFrame(
        rec, geometry=gpd.points_from_xy(rec["longitude"], rec["latitude"]), crs=WGS84
    ).to_crs(UTM35S)
    joined = gpd.sjoin(pts, unlab[["stand_id", "geometry"]], how="inner", predicate="within")
    out = joined[["stand_id", "pixel_id", "latitude", "longitude"]].reset_index(drop=True)
    n_stands_hit = out["stand_id"].nunique()
    log(f"  {len(out):,} existing pixels fall inside {n_stands_hit} of {len(unlab)} "
        "unlabelled stands")
    return out


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    unlab = build_unlabelled()
    bad = build_bad()
    good = build_good()

    all_stands = pd.concat([unlab, bad, good], ignore_index=True)
    all_stands = gpd.GeoDataFrame(all_stands, geometry="geometry", crs=UTM35S)
    assert all_stands["stand_id"].is_unique

    if OUT_GPKG.exists():
        OUT_GPKG.unlink()
    all_stands.to_file(OUT_GPKG, layer="sa_stands", driver="GPKG")
    log(f"wrote {len(all_stands)} stands -> {OUT_GPKG}")

    mapping = build_mapping(unlab)
    mapping.to_parquet(OUT_MAPPING, index=False)
    log(f"wrote {len(mapping):,} rows -> {OUT_MAPPING}")

    report = {
        "aoi_wgs84": AOI_WGS84,
        "bioregion_id": BIOREGION_ID,
        "good_buffer_km": BUFFER_M / 1000,
        "n_unlabelled": int(len(unlab)),
        "unlabelled_area_ha": float(unlab.to_crs(unlab.crs).area.sum() / 1e4),
        "n_bad": int(len(bad)),
        "n_good": int(len(good)),
        "n_total_stands": int(len(all_stands)),
        "mapping_rows": int(len(mapping)),
        "mapping_stands_hit": int(mapping["stand_id"].nunique()) if len(mapping) else 0,
        "square_half_m": SQUARE_HALF_M,
        "min_unlabelled_area_ha": MIN_UNLAB_AREA_M2 / 1e4,
        "bad_grid_thin_m": BAD_GRID_M,
        "bad_cap": BAD_CAP,
    }
    OUT_REPORT.write_text(json.dumps(report, indent=2))
    log(f"report -> {OUT_REPORT}")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
