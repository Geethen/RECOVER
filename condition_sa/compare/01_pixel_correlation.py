#!/usr/bin/env python
"""Analysis 1 -- pixel level: new 10 m DoR vs existing 30 m point metrics.

GUARDED: needs outputs/data/pixel_condition.parquet (written by
04_condition.py, which was re-running at the time this script was written --
see COMPARE_TASK.md timing note). Exits cleanly with a message if it is not
there yet; otherwise safe to just re-run.

Samples the new pixel-year DoR at each existing 30 m point, two ways (both
computed, `--method` picks which one the headline numbers use; state your
choice when quoting a figure):
  * nearest  -- the new pixel closest to the existing point (median match
               distance 3.98 m, p90 5.62 m, max 11.63 m -- see
               compare/common.py::build_pixel_match). Default, and the one
               used for the printed correlations.
  * mean3x3  -- mean over the up to 9 nearest new pixels (an ~30x30 m
               footprint approximating the existing point's own 30 m cell).

For both `dor_local` and `dor_global`, at the 2022 probe year (the existing
method's own epoch -- NLC2022, survey_year=2022 for every SA stand) and at
the 2017-2025 per-pixel mean (the new method's whole record), against:
  recovery_score, c_eco_sim, c_local_sim, composite_gpp, composite_svh,
  gpp_slope, svh_slope.

Writes compare/figures/01_*.png and compare/results_01_pixel.json.

Run:  ~/.pixi/envs/geo/python.exe compare/01_pixel_correlation.py [--method nearest|mean3x3]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C

import duckdb
import numpy as np
import pandas as pd

EXISTING_METRICS = [
    "recovery_score", "c_eco_sim", "c_local_sim", "composite_gpp",
    "composite_svh", "gpp_slope", "svh_slope",
]
PROBE_YEAR = 2022
RESULTS_JSON = C.COMPARE / "results_01_pixel.json"


def _new_dor_at_pixels(pixel_ids: np.ndarray) -> pd.DataFrame:
    """dor_local/dor_global at PROBE_YEAR and the 2017-2025 per-pixel mean, for
    exactly the matched new-pixel ids -- pulled with duckdb since
    pixel_condition.parquet is ~2 M rows x 9 years and we only want ~500k of
    them (55,551 matches x up to 9 years). `group by pixel_id` (avg) because
    ~0.87% of pixels are claimed by >1 stand (pipeline README: 30.6% overlap
    rate overall) and get one pixel_condition row per claiming stand for the
    same year -- confirmed by spot check the dor values are identical across
    those duplicate rows (same forest_type, same year, same embedding probed
    against the same pools), so avg() is a no-op on the value and only
    removes the row-count inflation it would otherwise cause in `n`."""
    ids = ",".join(str(int(i)) for i in np.unique(pixel_ids))
    con = duckdb.connect()
    at_year = con.execute(f"""
        select pixel_id, avg(dor_local) as dor_local_2022, avg(dor_global) as dor_global_2022
        from read_parquet('{C.PIXEL_CONDITION.as_posix()}')
        where pixel_id in ({ids}) and year = {PROBE_YEAR}
        group by pixel_id
    """).fetchdf()
    mean_all = con.execute(f"""
        select pixel_id, avg(dor_local) as dor_local_mean, avg(dor_global) as dor_global_mean
        from read_parquet('{C.PIXEL_CONDITION.as_posix()}')
        where pixel_id in ({ids})
        group by pixel_id
    """).fetchdf()
    return at_year.merge(mean_all, on="pixel_id", how="outer")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["nearest", "mean3x3"], default="nearest")
    args = ap.parse_args()

    if not C.PIXEL_CONDITION.exists():
        raise SystemExit(
            f"{C.PIXEL_CONDITION} does not exist yet -- 04_condition.py has not "
            "finished. Nothing else to do; re-run this script once it lands.")

    C.FIGURES.mkdir(parents=True, exist_ok=True)
    match = C.build_pixel_match()
    base = C.load_baseline_with_mapping()

    if args.method == "nearest":
        new_dor = _new_dor_at_pixels(match["nearest_pixel_id"].to_numpy())
        m = match.merge(new_dor, left_on="nearest_pixel_id", right_on="pixel_id", how="left")
    else:
        # 3x3 mean: pull DoR for every candidate neighbour pixel, then average
        # per existing point via common.load_pixel_match_3x3_mean.
        neigh = pd.read_parquet(C.require(C.PIXEL_MATCH_NEIGHBOURS))
        ids = ",".join(str(int(i)) for i in neigh["neighbour_pixel_id"].unique())
        con = duckdb.connect()
        at_year = con.execute(f"""
            select pixel_id, avg(dor_local) as dor_local_2022, avg(dor_global) as dor_global_2022
            from read_parquet('{C.PIXEL_CONDITION.as_posix()}')
            where pixel_id in ({ids}) and year = {PROBE_YEAR}
            group by pixel_id
        """).fetchdf()
        mean_all = con.execute(f"""
            select pixel_id, avg(dor_local) as dor_local_mean, avg(dor_global) as dor_global_mean
            from read_parquet('{C.PIXEL_CONDITION.as_posix()}')
            where pixel_id in ({ids})
            group by pixel_id
        """).fetchdf()
        neigh_vals = neigh.merge(at_year, left_on="neighbour_pixel_id", right_on="pixel_id", how="left") \
                          .merge(mean_all, left_on="neighbour_pixel_id", right_on="pixel_id", how="left",
                                 suffixes=("", "_m"))
        agg = neigh_vals.groupby(["stand_id", "pixel_id_existing"])[
            ["dor_local_2022", "dor_global_2022", "dor_local_mean", "dor_global_mean"]].mean()
        m = match.merge(agg, on=["stand_id", "pixel_id_existing"], how="left")

    # NOT a bare `pixel_id_existing` join: baseline_existing_README.md /
    # CHANGES_SA.md both establish that column is not a stable/unique key
    # (e.g. id 1558 occurs at two >1 km-apart lat/lons across two different
    # unlabelled stands in this very mapping table) -- a bare join fanned
    # 55,551 matches out to 62,895+ rows by mixing in an unrelated point's
    # metrics wherever ids collided. `stand_id` + `pixel_id_existing` together
    # are the mapping's own true composite key (each was built one row per
    # (stand, existing point) pair), which is what `match` and `base` both
    # carry, so join on both.
    m = m.merge(base[["stand_id", "pixel_id_existing"] + EXISTING_METRICS],
               on=["stand_id", "pixel_id_existing"], how="left")
    print(f"method={args.method}: {len(m):,} existing points with a new-pixel DoR sample")

    results = {"method": args.method, "n": int(len(m)), "correlations": {}}
    new_cols = ["dor_local_2022", "dor_global_2022", "dor_local_mean", "dor_global_mean"]
    for new_col in new_cols:
        print(f"\n--- {new_col} ---")
        results["correlations"][new_col] = {}
        for metric in EXISTING_METRICS:
            r = C.corr_report(m[new_col], m[metric], f"{new_col} vs {metric}")
            results["correlations"][new_col][metric] = r
        # one headline scatter per new_col: vs recovery_score
        C.scatter_hexbin(
            m[new_col], m["recovery_score"],
            xlabel=f"new {new_col}", ylabel="existing recovery_score",
            title=f"Pixel level ({args.method}): {new_col} vs recovery_score\n(n={len(m):,})",
            out_path=C.FIGURES / f"01_{new_col}_vs_recovery_score_{args.method}.png")

    RESULTS_JSON.write_text(json.dumps(results, indent=2, default=str))
    print(f"\n-> {RESULTS_JSON}")
    print(f"-> figures written to {C.FIGURES}")


if __name__ == "__main__":
    main()
