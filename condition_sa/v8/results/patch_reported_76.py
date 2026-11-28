"""2026-11-17: bioregion 76 added to deploy.SKIP after the criterion-1 rerun. The main 2022 run (41_) is redone, so
its calibration knots exclude 76; the robustness-variant outputs (and the stale, unreported 2025 main shards) only
get their stored `reported` flag set to False for 76 (that column is ~bioregion_id.isin(deploy.SKIP) in 41_).
Run: pixi run python v8/results/patch_reported_76.py"""
import glob
from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parent
files = [f for d in sorted(R.glob("v8_local_*")) if d.is_dir() and d.name not in ("v8_local_noniaps",)
         for f in sorted(d.glob("*2022_*.parquet"))]
files += sorted((R / "v8_local").glob("2025_*.parquet"))
files += [R / f for f in ("allnat_v8_local_national_2022.parquet", "cut010_v8_local_national_2022.parquet",
                          "cut020_v8_local_national_2022.parquet", "invref_v8_local_national_2022.parquet",
                          "near_v8_local_national_2022.parquet", "noadj_v8_local_national_2022.parquet",
                          "noold_allnat_v8_local_national_2022.parquet", "noold_noniaps_v8_local_national_2022.parquet",
                          "noold_v8_local_national_2022.parquet")]
n = 0
for f in files:
    d = pd.read_parquet(f)
    if "reported" not in d.columns:
        continue
    m = (d.bioregion_id == 76) & d.reported
    if m.any():
        d.loc[m, "reported"] = False
        tmp = Path(str(f) + ".tmp")
        d.to_parquet(tmp, index=False)
        tmp.replace(f)
        n += 1
print(f"{len(files)} files checked, {n} patched")
