"""VegMap L5 vegetation type (T_MAPCODE) of every national sample point and SBAPP plot (2026-10-25, for 59_).
Output: data/vegtype_v3.parquet (pid, vt, vt_name) for national_points_v3 and data/points.parquet.
Run: pixi run python v8/59a_vegtype_points.py
"""
import geopandas as gpd
import pandas as pd

import lib

GDB = lib.HERE.parents[2] / "data" / "BioregionsSimple.gdb"


def main():
    V = gpd.read_file(GDB, layer="IEM_5_13_4_1_260326VegetationTypesL5")[["T_MAPCODE", "T_Name", "geometry"]]
    N = pd.concat([pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet", columns=["pid", "x", "y"]),
                   pd.read_parquet(lib.HERE / "data" / "points.parquet", columns=["pid", "x", "y"])]).drop_duplicates("pid")
    g = gpd.GeoDataFrame(N[["pid"]], geometry=gpd.points_from_xy(N.x, N.y), crs=V.crs)
    j = gpd.sjoin(g, V, how="left", predicate="within").drop_duplicates("pid")
    out = pd.DataFrame({"pid": j.pid, "vt": j.T_MAPCODE.fillna("NA"), "vt_name": j.T_Name.fillna("NA")})
    out.to_parquet(lib.HERE / "data" / "vegtype_v3.parquet", index=False)
    print(len(out), "points;", out.vt.nunique(), "types;", (out.vt == "NA").mean().round(4), "unmatched")


if __name__ == "__main__":
    main()
