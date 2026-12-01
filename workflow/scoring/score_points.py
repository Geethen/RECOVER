"""Scores every old-field pixel and national sample point with the deployed DoR (bioregion scope, national calibration).

Score = scorer.score_final (the full DoR: the configured combination of the converted-land, adjacent-bioregion and
core-invaded DoRs against the stable near-natural reference pool; per-bioregion whitener, 3 km exclusion; see
common/scorer.py) -> scorer.calibrate_final (monotone spline, one national curve per year, giving the 0-1
condition index `cindex`). The national knots are fitted on this run's scores of the national sample points
(results/point_scores_calibration_<year>.json). This script gives the point estimate only; the 95% interval and
the class (near-natural / indeterminate / severely degraded) come from scoring/score_oldfields.py.

Speed, value-preserving: the unit-normalised embeddings of every other-bioregion near-natural point are
computed once for all models; k-NN = one MKL product per pool and 2,048-row chunk + one sparse_distance_matrix
for the 3 km exclusions + the numba top-k kernel; the calibration is a closed-form Hermite spline. Larger
chunks change MKL's summation order and the last bit of some distances. If a shard of an earlier run exists in
results/abandoned/, the number of pixels whose raw DoR differs from it is printed.

Inputs: data/extracted/aef/abandoned/ (points.parquet and the <year>_*.parquet embedding shards), and the
  national sample and embeddings loaded by scorer.national (data/points/).
Outputs: results/point_scores/<year>_<shard>.parquet (pid, bioregion_id, dor, cindex, reported),
  results/point_scores/models_<year>.json (pool sizes per bioregion, bioregions without a model),
  results/point_scores_national_<year>.parquet (sample points, same columns + role, cultivated_test),
  results/point_scores_calibration_<year>.json (knots).
`reported` is False for bioregions on scorer.SKIP (scored but left out of the reported results).
Settings: scorer.CONFIG (default "v3_k25"; DOR_CONFIG selects an earlier setting).
Run: pixi run python workflow/scoring/score_points.py 2022 [2025]
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import paths
import scorer
import shared
from shared import EMB

AEF = paths.EXTRACTED / "aef" / "abandoned"
OUT = paths.RESULTS / "point_scores"
OLD = paths.RESULTS / "abandoned"
OUT.mkdir(parents=True, exist_ok=True)


def run(year):
    t0 = time.time()
    N = scorer.national(year)
    oth_u = scorer.unit_rows(N[EMB].to_numpy(np.float32))
    models, why = {}, {}
    for b in sorted(int(v) for v in N["bioregion_id"].dropna().unique()):
        m = scorer.build(N, b, year, oth_u=oth_u)
        (models if not isinstance(m, str) else why)[b] = m
    print(f"{year}: {len(models)} models ({time.time() - t0:.0f}s); none for {sorted(why)}", flush=True)
    (OUT / f"models_{year}.json").write_text(json.dumps({"models": {b: m.info for b, m in models.items()},
                                                         "no_model": why}, indent=1, default=int))

    def score(df, X):
        conv = np.full(len(df), np.nan, np.float32)
        b_all = df["bioregion_id"].to_numpy()
        ok = np.isfinite(X).all(1)
        for b in np.unique(b_all):
            if int(b) in models:
                i = np.flatnonzero((b_all == b) & ok)
                if len(i):
                    conv[i] = scorer.score_final(models[int(b)], X[i], df[["x", "y"]].to_numpy()[i])
        return conv

    cf = paths.RESULTS / f"point_scores_national_{year}.parquet"
    t = time.time()
    conv = score(N, N[EMB].to_numpy(np.float32))
    # knots from this run's national scores
    scorer.fit_final_calibration(year, pd.DataFrame({"pid": N.pid, "role": N.role, "bioregion_id": N.bioregion_id,
                                                     "cultivated_test": N.cultivated_test, "dor": conv}))
    pd.DataFrame({"pid": N.pid, "role": N.role, "bioregion_id": N.bioregion_id, "cultivated_test": N.cultivated_test,
                  "dor": conv, "cindex": scorer.calibrate_final(conv, year),
                  "reported": ~N.bioregion_id.isin(list(scorer.SKIP))}).to_parquet(cf, index=False)
    print(f"controls: {len(N):,} points ({time.time() - t:.0f}s)", flush=True)

    pts = pd.read_parquet(AEF / "points.parquet", columns=["pid", "x", "y", "bioregion_id"]).set_index("pid")
    shards = [s for s in sorted(glob.glob(str(AEF / f"{year}_*.parquet"))) if "tmp" not in s]
    t, n_px, mism = time.time(), 0, 0
    for s in shards:
        name = Path(s).name
        e = pd.read_parquet(s)
        df = pts.loc[e["pid"].to_numpy()].reset_index()
        conv = score(df, e[EMB].to_numpy(np.float32))
        r = pd.DataFrame({"pid": df.pid, "bioregion_id": df.bioregion_id, "dor": conv,
                          "cindex": scorer.calibrate_final(conv, year), "reported": ~df.bioregion_id.isin(list(scorer.SKIP))})
        if (OLD / name).exists():
            o = pd.read_parquet(OLD / name, columns=["pid", "dor"])
            mism += int((~np.isclose(o.dor.to_numpy(), conv, rtol=0, atol=0, equal_nan=True)).sum()) \
                if (o.pid.to_numpy() == r.pid.to_numpy()).all() else len(r)
        tmp = OUT / (Path(s).stem + ".tmp.parquet")
        r.to_parquet(tmp, index=False)
        tmp.replace(OUT / name)
        n_px += len(r)
    dt = time.time() - t
    print(f"{year}: {n_px:,} pixels in {dt:.0f}s ({dt / n_px * 1e6:.1f} us/pixel); pixels whose raw DoR differs from "
          f"the previous run: {mism}", flush=True)


for y in sys.argv[1:]:
    run(int(y))
