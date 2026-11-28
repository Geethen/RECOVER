"""Natural-land criteria 1-3 re-extracted for EVERY point of the national sample (user, 2026-11-16: "fix criterion 1
and re-extract, then adopt").

Criterion 1 fix: scripts/extraction/sample_reference_points.py:get_natural_mask tested the natural-forest layer with
nf.gte(0.52) on the raw band B0, which is stored as probability x 250 (EE catalog: "scaled to [0-250]"), so any
pixel with B0 >= 1 passed. The documented rule is probability >= 0.52, i.e. B0 >= 130 (0.52 x 250).

Criteria (as the manuscript, Table 1):
  1  SBTN natural lands 2020 == 1  OR  natural forest 2020 B0 / 250 >= 0.52
  2  gHM 2022 <= 0.1
  3  BII All (1 km) >= 0.7
Same layers and sampling as 22_grid_natural_flags.py (nearest pixel at 30 m, EPSG:4326).

Output: national/data/natural_criteria_all.parquet (pid, sbtn, nf, ghm, bii, c1, c1_raw, c2, c3, natural, natural_raw)
  natural_raw = the old code's rule (B0 >= 1), kept to compare with the flags the points were selected with.
Run:    pixi run -e gee python national/23_natural_criteria_all.py   (resumes from data/natural_criteria_parts/)
"""
import os
import importlib.util
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import ee
import pandas as pd

HERE = Path(__file__).resolve().parent
PTS = HERE.parent / "v8" / "data" / "national_points_v3.parquet"
OUT = HERE / "data" / "natural_criteria_all.parquet"
PARTS = HERE / "data" / "natural_criteria_parts"
CHUNK = 2000
NF_MIN = 130          # 0.52 x 250

_s = importlib.util.spec_from_file_location("g22", HERE / "22_grid_natural_flags.py")
g22 = importlib.util.module_from_spec(_s)
_s.loader.exec_module(g22)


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
