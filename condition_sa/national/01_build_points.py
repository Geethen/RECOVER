"""National point table for the 2022 DoR run, built only from data the original
(GPP/SVH + embedding) method already extracted.

Why points, and why only 2022: the original method sampled AlphaEarth at
points, for 2022 only. No 2017-2025 annual stack exists nationally, so the
trajectory step cannot run from existing data; this run is the condition
(DoR) step only, at point grain.

Sources (all carry their own 2022 embedding in the same row -- no join on
pixel_id, which is not a unique key in the recovering_eco* files):
  * code/data/ref_samples_eco*.parquet   (~1.52 M points: natural flag, SANLC 2022 class, bioregion)
  * code/data/extracted_natural_labels.parquet (~330 k national FSCS points: natural flag;
    fills ecoregion 81, the Highveld, which ref_samples barely covers)

Every point is then sampled on the rasters the SA pilot used, so roles are
defined the same way nationally:
  * data/sec_nat_1990rc.tif  == 10  -> abandoned (secondary natural since 1990)
  * data/bioregions_30m.tif         -> bioregion_id (the pilot's "forest type")
  * NLC 2022 7-class                -> sanlc (FSCS points only; ref_samples carry it)

Roles:
  unlabelled = abandoned (the probes being assessed)
  good       = natural == 1 and SANLC 1 (natural) and not abandoned
  bad        = natural == 0 and SANLC 4 (built-up) or 5 (cropland) and not abandoned
               (the converted-land end-member; SANLC 5 points are also the cultivated test set)
  other      = everything else (scored for nothing)

Output: national/data/points.parquet
Run:    python national/01_build_points.py --nlc <path to nlc2022_7class.tif>
        [--data-in <code/data>] [--rasters <postdoc2/data>]
"""
from __future__ import annotations

import argparse
import ast
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]                      # .../code
PROJ = CODE.parent                          # .../postdoc2
DATA_IN = CODE / "data"
RASTERS = PROJ / "data"
OUT = HERE / "data"
EMB = [f"A{i:02d}" for i in range(64)]
ALBERS = ("+proj=aea +lat_0=0 +lon_0=25 +lat_1=-24 +lat_2=-33 "
          "+x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")


def sample(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Nearest-cell value of a single-band raster at lon/lat (nodata -> -1)."""
    with rasterio.open(path) as r:
        tr = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True)
        x, y = tr.transform(lon, lat)
        rows, cols = rasterio.transform.rowcol(r.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        out = np.full(len(lon), -1, dtype=np.int32)
        ok = (rows >= 0) & (rows < r.height) & (cols >= 0) & (cols < r.width)
        band = r.read(1)                    # national 30 m int8/uint8: ~2.8 GB at most
        v = band[rows[ok], cols[ok]].astype(np.int32)
        if r.nodata is not None:
            v[v == int(r.nodata)] = -1
        out[ok] = v
        del band
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--nlc", required=True, help="nlc2022_7class.tif (unzipped)")
    ap.add_argument("--data-in", type=Path, default=DATA_IN,
                    help="folder with ref_samples_eco*.parquet and extracted_natural_labels.parquet")
    ap.add_argument("--rasters", type=Path, default=RASTERS,
                    help="folder with sec_nat_1990rc.tif and bioregions_30m.tif")
    args = ap.parse_args()
    data_in, rasters = args.data_in, args.rasters
    OUT.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()

    emb_sel = ", ".join(f'CAST("{c}" AS FLOAT) AS "{c}"' for c in EMB)
    ref = con.execute(f"""
        SELECT latitude AS lat, longitude AS lon, CAST("natural" AS INT) AS natural,
               CAST(sanlc_2022 AS INT) AS sanlc, CAST(eco_id AS INT) AS eco_id,
               {emb_sel}
        FROM read_parquet('{(data_in / "ref_samples_eco*.parquet").as_posix()}', union_by_name=true)
        WHERE A00 IS NOT NULL""").df()
    ref["source"] = "ref_samples"
    print(f"ref_samples: {len(ref):,}")

    fs = con.execute(f"""
        SELECT geo, CAST("natural" AS INT) AS natural, {emb_sel}
        FROM '{(data_in / "extracted_natural_labels.parquet").as_posix()}'
        WHERE A00 IS NOT NULL""").df()
    xy = np.array([ast.literal_eval(g)["coordinates"] for g in fs["geo"]])
    fs["lon"], fs["lat"] = xy[:, 0], xy[:, 1]
    fs = fs.drop(columns="geo")
    fs["sanlc"] = sample(Path(args.nlc), fs["lon"].to_numpy(), fs["lat"].to_numpy())
    fs["eco_id"] = -1
    fs["source"] = "fscs"
    print(f"FSCS: {len(fs):,}")

    pts = pd.concat([ref, fs], ignore_index=True)
    # The two sample sets can share a location; keep ref_samples' copy.
    key = pts["lat"].round(5).astype(str) + "," + pts["lon"].round(5).astype(str)
    dup = key.duplicated(keep="first")
    print(f"dropping {int(dup.sum()):,} duplicate locations")
    pts = pts[~dup].reset_index(drop=True)

    lon, lat = pts["lon"].to_numpy(), pts["lat"].to_numpy()
    pts["secnat"] = sample(rasters / "sec_nat_1990rc.tif", lon, lat)
    pts["bioregion_id"] = sample(rasters /"bioregions_30m.tif", lon, lat)
    x, y = Transformer.from_crs("EPSG:4326", ALBERS, always_xy=True).transform(lon, lat)
    pts["x"], pts["y"] = np.asarray(x, np.float64), np.asarray(y, np.float64)

    nat = pts["natural"].fillna(-1).to_numpy(np.int32)
    lc = pts["sanlc"].fillna(-1).to_numpy(np.int32)
    aband = pts["secnat"].to_numpy() == 10
    role = np.full(len(pts), "other", dtype=object)
    role[aband] = "unlabelled"
    role[~aband & (nat == 1) & (lc == 1)] = "good"
    role[~aband & (nat == 0) & np.isin(lc, [4, 5])] = "bad"
    pts["role"] = role
    pts["cultivated_test"] = (pts["role"] == "bad") & (pts["sanlc"] == 5)
    pts = pts[pts["bioregion_id"] > 0].reset_index(drop=True)
    pts["point_id"] = np.arange(len(pts), dtype=np.int64)

    print(pts.groupby("role").size().to_string())
    print(f"bioregions: {pts['bioregion_id'].nunique()}")
    cols = ["point_id", "source", "lat", "lon", "x", "y", "bioregion_id", "eco_id",
            "natural", "sanlc", "secnat", "role", "cultivated_test"] + EMB
    pts[cols].to_parquet(OUT / "points.parquet", index=False)
    print(f"wrote {OUT / 'points.parquet'} ({len(pts):,} rows)")


if __name__ == "__main__":
    main()
