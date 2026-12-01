"""Population accounting table (supplementary): how many old-field pixels enter each step of the analysis.

Per bioregion (with its biome): abandoned area (all pixels of the 1990 abandoned layer), still natural in SANLC
2022, with a trajectory class, scored (= the results population: still natural + trajectory class + reported
bioregion), with a local score, and why a bioregion is not reported (scorer.SKIP). Area in kha (0.09 ha / pixel).

Inputs: data/extracted/aef/abandoned/points.parquet, results/trajectory_gpp_svh.parquet,
        results/oldfield_scores/2022_*.parquet, data/extracted/summary_bioregion.csv
Outputs: results/population_table.csv (per bioregion) and results/population_table_biome.csv
Run: pixi run python workflow/numbers/population_table.py
"""
import glob

import numpy as np
import pandas as pd

import paths
import scorer
import shared

pc = paths.load_script("numbers/matrix_checks.py", "pc")
HA = 0.09


def main():
    p = pd.read_parquet(paths.EXTRACTED / "aef" / "abandoned" / "points.parquet",
                        columns=["pid", "lon", "lat", "bioregion_id", "sanlc_2022"])
    p["lon5"], p["lat5"] = np.round(p.lon, 5), np.round(p.lat, 5)
    tr = pd.read_parquet(paths.RESULTS / "trajectory_gpp_svh.parquet", columns=["lon5", "lat5"])
    tr["has_traj"] = True
    p = p.merge(tr, on=["lon5", "lat5"], how="left")
    p["has_traj"] = p.has_traj.fillna(False).astype(bool)
    r = pd.concat([pd.read_parquet(f, columns=["pid", "r_km"])
                   for f in glob.glob(str(paths.RESULTS / "oldfield_scores" / "2022_*.parquet")) if "tmp" not in f])
    p = p.merge(r, on="pid", how="left")
    p["natural"] = p.sanlc_2022.isin([1, 2])
    p["reported"] = ~p.bioregion_id.isin(list(scorer.SKIP))
    p["scored"] = p.natural & p.has_traj & p.reported
    p["local"] = p.scored & p.r_km.notna()
    nm = pd.read_csv(paths.EXTRACTED / "summary_bioregion.csv", usecols=[0, 1])
    nm = dict(zip(nm.bioregion_id, nm.bioregion))
    g = p.groupby("bioregion_id").agg(abandoned=("pid", "size"), still_natural=("natural", "sum"),
                                      with_trajectory=("has_traj", "sum"), scored=("scored", "sum"),
                                      local=("local", "sum"))
    for c in g.columns:
        g[c] = (g[c] * HA / 1e3).round(1)
    g = g.reset_index()
    g.insert(1, "bioregion", g.bioregion_id.map(nm).fillna("(not in sample)"))
    g.insert(2, "biome", g.bioregion_id.astype(int).map(pc.BIOME).fillna("other"))
    g["not_reported_because"] = g.bioregion_id.astype(int).map(scorer.SKIP).fillna("")
    g = g.sort_values(["biome", "abandoned"], ascending=[True, False])
    g.to_csv(paths.RESULTS / "population_table.csv", index=False)
    b = g.groupby("biome")[["abandoned", "still_natural", "with_trajectory", "scored", "local"]].sum()
    b.loc["Total"] = b.sum()
    b["scored_share_of_still_natural"] = (b.scored / b.still_natural).round(3)
    b.to_csv(paths.RESULTS / "population_table_biome.csv")
    print(b.to_string())
    print(g[g.not_reported_because != ""][["bioregion_id", "bioregion", "biome", "still_natural",
                                          "not_reported_because"]].to_string(index=False))


if __name__ == "__main__":
    main()
