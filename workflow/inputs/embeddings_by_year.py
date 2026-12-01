"""Collects one year's AlphaEarth embedding for every extracted point, so points can be scored in years other than 2022.

Points come from the national sample, sample rounds 1 and 2, and the thicket scope (including expert test points).
The script reads the <scope>/<year>_*.parquet shards, keeps finite rows and keeps one row per point_id (the first
shard wins; a point extracted twice gives the same values).

Inputs:  data/extracted/aef/{sample, sample2/r1, sample2/r2, thicket}/<year>_*.parquet
Outputs: data/points/emb_<year>.parquet (pid, A00..A63)
Run:     pixi run python workflow/inputs/embeddings_by_year.py <year>
"""
import paths
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

AEF = paths.EXTRACTED / "aef"
EMB = [f"A{i:02d}" for i in range(64)]

year = int(sys.argv[1])
frames = []
for scope in ("sample", "sample2/r1", "sample2/r2", "thicket"):
    for f in sorted(glob.glob(str(AEF / scope / f"{year}_*.parquet"))):
        t = pq.read_table(f, columns=["point_id"] + EMB).to_pandas()
        frames.append(t)
e = pd.concat(frames, ignore_index=True).rename(columns={"point_id": "pid"})
e = e[np.isfinite(e[EMB].to_numpy(np.float32)).all(1)].drop_duplicates("pid").reset_index(drop=True)
e[EMB] = e[EMB].astype(np.float32)
e.to_parquet(paths.POINTS / f"emb_{year}.parquet", index=False)
print(f"{year}: {len(e):,} points with a finite embedding -> data/emb_{year}.parquet")
