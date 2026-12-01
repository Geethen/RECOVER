"""Applies the natural-land criteria 1-3 to every point of the national sample, from Earth Engine layers.

Criteria (Table 1 of the article):
  1  SBTN natural lands 2020 == 1  OR  natural forest 2020 probability >= 0.52
  2  global Human Modification (gHM) 2022 <= 0.1
  3  Biodiversity Intactness Index (BII, All, 1 km) >= 0.7
The natural-forest layer stores probability x 250 in band B0 (scaled to 0-250), so probability >= 0.52 is B0 >= 130
(0.52 x 250). Testing B0 >= 0.52 directly would pass every pixel with B0 >= 1; that variant is kept as c1_raw and
natural_raw only to show how many points it would have admitted. Layers and sampling are those of
workflow/inputs/natural_criteria_grid.py (nearest pixel at 30 m, EPSG:4326). Points are sent in chunks of 2,000
and the script resumes from the chunks already saved.

Inputs:  data/points/national_points_v3.parquet, Earth Engine layers
Outputs: data/extracted/natural_criteria_all.parquet (pid, sbtn, nf, ghm, bii, c1, c1_raw, c2, c3, natural,
         natural_raw); chunks in data/extracted/natural_criteria_parts/
Run:     pixi run -e gee python workflow/inputs/natural_criteria_all.py
"""
import paths
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import pandas as pd

PTS = paths.POINTS / "national_points_v3.parquet"
OUT = paths.EXTRACTED / "natural_criteria_all.parquet"
PARTS = paths.EXTRACTED / "natural_criteria_parts"
CHUNK = 2000
NF_MIN = 130          # 0.52 x 250

g22 = paths.load_script("inputs/natural_criteria_grid.py", "g22")


def part(i, df):
    f = PARTS / f"{i:04d}.parquet"
    if f.exists():
        return len(df)
    rows = g22.one(df)
    if len(rows) != len(df):
        print(f"chunk {i}: {len(rows)} of {len(df)} rows", flush=True)
        return 0
    pd.DataFrame(rows).to_parquet(f, index=False)
    return len(rows)


def main():
    ee.Initialize(project=os.environ.get("EE_PROJECT", "ee-gsingh"), opt_url="https://earthengine-highvolume.googleapis.com")
    PARTS.mkdir(parents=True, exist_ok=True)
    P = pd.read_parquet(PTS, columns=["pid", "lon", "lat"])
    chunks = [P.iloc[i:i + CHUNK] for i in range(0, len(P), CHUNK)]
    print(len(P), "points,", len(chunks), "chunks", flush=True)
    for attempt in range(3):
        with ThreadPoolExecutor(10) as ex:
            got = list(ex.map(lambda a: part(*a), enumerate(chunks)))
        missing = [i for i, n in enumerate(got) if n == 0]
        print(f"pass {attempt + 1}: {len(missing)} chunks missing", flush=True)
        if not missing:
            break
    D = pd.concat([pd.read_parquet(f) for f in sorted(PARTS.glob("*.parquet"))], ignore_index=True)
    D = D.drop_duplicates("pid")
    for c in ("sbtn", "nf", "ghm", "bii"):
        D[c] = pd.to_numeric(D[c], errors="coerce")
    D["c1"] = (D.sbtn == 1) | (D.nf >= NF_MIN)
    D["c1_raw"] = (D.sbtn == 1) | (D.nf >= 0.52)
    D["c2"] = D.ghm <= 0.1
    D["c3"] = D.bii >= 0.7
    D["natural"] = (D.c1 & D.c2 & D.c3).astype(int)
    D["natural_raw"] = (D.c1_raw & D.c2 & D.c3).astype(int)
    D.to_parquet(OUT, index=False)
    print(f"{len(D):,} of {len(P):,} points; natural {D.natural.mean():.3f}, natural_raw {D.natural_raw.mean():.3f}")


if __name__ == "__main__":
    main()
