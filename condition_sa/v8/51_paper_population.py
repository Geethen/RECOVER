"""Population accounting table for the paper (supplementary table; reviewer round 2, 2026-10-18).

Per bioregion (with its biome): abandoned area (all pixels of the 1990 abandoned layer), still natural in SANLC
2022, with a trajectory class, scored (= the results population: still natural + trajectory class + reported
bioregion), with a local score, and why a bioregion is not reported (deploy.SKIP). Area in kha (0.09 ha / pixel).
Output: results/paper_population.csv (per bioregion) and results/paper_population_biome.csv
Run: pixi run python v8/51_paper_population.py
"""
import glob
import importlib.util

import numpy as np
import pandas as pd

import deploy
import lib

_s = importlib.util.spec_from_file_location("pc", lib.HERE / "43_paper_checks.py")
pc = importlib.util.module_from_spec(_s)
_s.loader.exec_module(pc)
HA = 0.09


def main():
    p = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                        columns=["pid", "lon", "lat", "bioregion_id", "sanlc_2022"])
    p["lon5"], p["lat5"] = np.round(p.lon, 5), np.round(p.lat, 5)
    tr = pd.read_parquet(lib.HERE / "results" / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5"])
    tr["has_traj"] = True
    p = p.merge(tr, on=["lon5", "lat5"], how="left")
    p["has_traj"] = p.has_traj.fillna(False).astype(bool)
    r = pd.concat([pd.read_parquet(f, columns=["pid", "r_km"])
                   for f in glob.glob(str(lib.HERE / "results" / "v8_local" / "2022_*.parquet")) if "tmp" not in f])
    p = p.merge(r, on="pid", how="left")
    p["natural"] = p.sanlc_2022.isin([1, 2])
    p["reported"] = ~p.bioregion_id.isin(list(deploy.SKIP))
    p["scored"] = p.natural & p.has_traj & p.reported
    p["local"] = p.scored & p.r_km.notna()
    nm = pd.read_csv(lib.HERE.parent / "national" / "data" / "summary_bioregion.csv", usecols=[0, 1])
    nm = dict(zip(nm.bioregion_id, nm.bioregion))
    g = p.groupby("bioregion_id").agg(abandoned=("pid", "size"), still_natural=("natural", "sum"),
                                      with_trajectory=("has_traj", "sum"), scored=("scored", "sum"),
                                      local=("local", "sum"))
    for c in g.columns:
        g[c] = (g[c] * HA / 1e3).round(1)
    g = g.reset_index()
    g.insert(1, "bioregion", g.bioregion_id.map(nm).fillna("(not in sample)"))
    g.insert(2, "biome", g.bioregion_id.astype(int).map(pc.BIOME).fillna("other"))
    g["not_reported_because"] = g.bioregion_id.astype(int).map(deploy.SKIP).fillna("")
    g = g.sort_values(["biome", "abandoned"], ascending=[True, False])
    g.to_csv(lib.HERE / "results" / "paper_population.csv", index=False)
    b = g.groupby("biome")[["abandoned", "still_natural", "with_trajectory", "scored", "local"]].sum()
    b.loc["Total"] = b.sum()
    b["scored_share_of_still_natural"] = (b.scored / b.still_natural).round(3)
    b.to_csv(lib.HERE / "results" / "paper_population_biome.csv")
    print(b.to_string())
    print(g[g.not_reported_because != ""][["bioregion_id", "bioregion", "biome", "still_natural",
                                          "not_reported_because"]].to_string(index=False))


if __name__ == "__main__":
    main()
