"""Applies the natural-land criteria of natural_criteria_all.py to the roles in the national point table.

Roles are those of workflow/inputs/sample_points.py and workflow/inputs/sample_round_raster_candidates.py, with
`natural` now the criteria 1-3 for every point (also the 240 m grid points, which were first selected with SANLC only):
  good       -> stays good only if natural == 1, else "other"
  bad        -> stays bad only if natural == 0, else "other"
  unlabelled -> unchanged (old fields do not depend on the criteria)
Points that change role are kept as "other", never deleted, because they still count, for example in the core
invaded pool. The table is written in place after a one-time backup; roles are always rebuilt from the backup, so a
second run gives the same result.

Inputs:  data/points/national_points_v3.parquet, data/extracted/natural_criteria_all.parquet
Outputs: data/points/national_points_v3.parquet (rewritten), backup
         data/points/national_points_v3_pre_crit1_2026-11-16.parquet, summary
         data/extracted/natural_criteria_roles.json
Run:     pixi run python workflow/inputs/natural_criteria_apply.py
"""
import paths
import json
import shutil
from pathlib import Path

import pandas as pd

V3 = paths.POINTS / "national_points_v3.parquet"
BAK = V3.with_name("national_points_v3_pre_crit1_2026-11-16.parquet")
CRIT = paths.EXTRACTED / "natural_criteria_all.parquet"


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
    (paths.EXTRACTED / "natural_criteria_roles.json").write_text(json.dumps(out, indent=1))
    print(json.dumps({k: v for k, v in out.items() if k != "by_bioregion_good"}, indent=1))


if __name__ == "__main__":
    main()
