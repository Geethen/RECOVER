"""Adopt the re-extracted natural-land criteria (23_natural_criteria_all.py) in the deployed point table
(user, 2026-11-16: fix criterion 1, re-extract, adopt as the deployed result).

Roles as 01_build_points.py / 13_raster_candidates.py, with `natural` now the corrected criteria 1-3 for every point
(also the 240 m grid points, which before had SANLC only):
  good       -> stays good only if natural == 1, else "other"
  bad        -> stays bad only if natural == 0, else "other"
  unlabelled -> unchanged (old fields do not depend on the criteria)
Points that change role are kept as "other" (they still count, e.g., in the core invaded pool), never deleted.

Writes v8/data/national_points_v3.parquet in place after a one-time backup to
v8/data/national_points_v3_pre_crit1_2026-11-16.parquet (the roles are always rebuilt from the backup, so a rerun is
idempotent). Summary: national/data/natural_criteria_roles.json.
Run: pixi run python national/24_apply_natural_criteria.py
"""
import json
import shutil
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
V3 = HERE.parent / "v8" / "data" / "national_points_v3.parquet"
BAK = V3.with_name("national_points_v3_pre_crit1_2026-11-16.parquet")
CRIT = HERE / "data" / "natural_criteria_all.parquet"


def main():
    if not BAK.exists():
        shutil.copy2(V3, BAK)
    N = pd.read_parquet(BAK)
    C = pd.read_parquet(CRIT, columns=["pid", "natural", "natural_raw", "c1", "c1_raw", "c2", "c3"]).set_index("pid")
    miss = ~N.pid.isin(C.index)
    if miss.any():
        raise SystemExit(f"{int(miss.sum())} points have no criteria")
    nat = N.pid.map(C["natural"]).to_numpy()
    grid = N.pid.astype(str).str.startswith("ras").to_numpy()
    old = N.role.to_numpy().copy()
    new = old.copy()
    new[(old == "good") & (nat != 1)] = "other"
    new[(old == "bad") & (nat == 1)] = "other"
    N["role"] = new
    N.to_parquet(V3, index=False)

    def tab(m):
        return {r: {"before": int(((old == r) & m).sum()), "after": int(((new == r) & m).sum())}
                for r in ("good", "bad", "unlabelled")}
    raw = N.pid.map(C["natural_raw"]).to_numpy()
    g0 = (old == "good") & ~grid
    out = {"all": tab(pd.Series(True, index=N.index).to_numpy()), "grid": tab(grid), "original": tab(~grid),
           # how well the re-extraction reproduces the flags the original points were selected with (old code's rule)
           "original_good_pass_raw_rule": float(raw[g0].mean()), "original_good_pass_fixed_rule": float(nat[g0].mean()),
           "original_bad_fail_raw_rule": float((raw[(old == "bad") & ~grid] == 0).mean()),
           "by_bioregion_good": {int(b): {"before": int(((old == "good") & (N.bioregion_id == b)).sum()),
                                          "after": int(((new == "good") & (N.bioregion_id == b)).sum())}
                                 for b in sorted(N.bioregion_id.dropna().unique())}}
    for c in ("c1", "c1_raw", "c2", "c3"):
        out[f"original_good_pass_{c}"] = float(N.pid.map(C[c]).to_numpy()[g0].astype(bool).mean())
    (HERE / "data" / "natural_criteria_roles.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "by_bioregion_good"}, indent=1))


if __name__ == "__main__":
    main()
