"""One year's AlphaEarth embedding for every extracted point (national sample, sample2 rounds 1-2,
thicket scope incl. expert and RF-plot points), so v8 can be scored in years other than 2022.

Reads <scope>/<year>_*.parquet shards, keeps finite rows, one row per point_id (first shard wins;
the same point extracted twice gives the same values). Output: v8/data/emb_<year>.parquet (pid, A00..A63).
Run: pixi run python v8/26_year_embeddings.py 2025
"""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

HERE = Path(__file__).resolve().parent
AEF = HERE.parent / "national" / "data" / "aef"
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
e.to_parquet(HERE / "data" / f"emb_{year}.parquet", index=False)
print(f"{year}: {len(e):,} points with a finite embedding -> data/emb_{year}.parquet")
