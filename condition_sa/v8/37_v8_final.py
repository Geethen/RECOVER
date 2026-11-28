"""FINAL deployed v8: score every abandoned pixel and the national sample points (controls).

Score = deploy.score_final (the full v8 DoR: mean of the converted-land, adjacent-bioregion and core-NIAPS
DoRs against the stable-natural good pool; k = 25, 3 km exclusion, per-bioregion whitener) ->
deploy.calibrate_final (ClassicHCAS monotone spline, one national curve per year, knots fitted on the national
sample's raw v8 scores, results/v8_final_calibration_<year>.json). See deploy.py and V8_SUMMARY.md.

Speed, value-preserving (the raw score is checked bit for bit against the stored 28_score_abandoned.py `dor`
per shard): unit-normalised embeddings of every other-bioregion natural are computed once for all models;
k-NN = one MKL product per pool and 2,048-row chunk + one sparse_distance_matrix for the 3 km exclusions +
the numba top-k kernel; the calibration is a closed-form Hermite spline. Larger chunks were tested and
rejected: they change MKL's summation order and the last bit of some distances.
Outputs: results/v8_final/<year>_<cell>.parquet (pid, bioregion_id, dor, v8, reported),
         results/v8_final_national_<year>.parquet (sample points, same columns + role, cultivated_test).
`reported` is False for bioregions on deploy.SKIP (scored but left out of reported results).
Settings: deploy.CONFIG (since 2026-11-10 the nested-BO pick: k 17, mean of the terms, ...; see deploy.py).
The calibration knots are fitted on this run's national-sample scores (2026-11-10).
Run: pixi run python v8/37_v8_final.py 2025 2022
"""
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import deploy
import lib
from lib import EMB

AEF = lib.HERE.parent / "national" / "data" / "aef" / "abandoned"
OUT = lib.HERE / "results" / "v8_final"
OLD = lib.HERE / "results" / "abandoned"
OUT.mkdir(parents=True, exist_ok=True)


def run(year):
    t0 = time.time()
    N = deploy.national(year)
    oth_u = deploy.unit_rows(N[EMB].to_numpy(np.float32))
    models, why = {}, {}
    for b in sorted(int(v) for v in N["bioregion_id"].dropna().unique()):
        m = deploy.build(N, b, year, oth_u=oth_u)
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
                    conv[i] = deploy.score_final(models[int(b)], X[i], df[["x", "y"]].to_numpy()[i])
        return conv

    cf = lib.HERE / "results" / f"v8_final_national_{year}.parquet"
    t = time.time()
    conv = score(N, N[EMB].to_numpy(np.float32))
    # knots from THIS run's national scores (since 2026-11-10; before, from 28_'s national_scored_<year>)
    deploy.fit_final_calibration(year, pd.DataFrame({"pid": N.pid, "role": N.role, "bioregion_id": N.bioregion_id,
                                                     "cultivated_test": N.cultivated_test, "dor": conv}))
    pd.DataFrame({"pid": N.pid, "role": N.role, "bioregion_id": N.bioregion_id, "cultivated_test": N.cultivated_test,
                  "dor": conv, "v8": deploy.calibrate_final(conv, year),
                  "reported": ~N.bioregion_id.isin(list(deploy.SKIP))}).to_parquet(cf, index=False)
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
                          "v8": deploy.calibrate_final(conv, year), "reported": ~df.bioregion_id.isin(list(deploy.SKIP))})
        if (OLD / name).exists():
            o = pd.read_parquet(OLD / name, columns=["pid", "dor"])
            mism += int((~np.isclose(o.dor.to_numpy(), conv, rtol=0, atol=0, equal_nan=True)).sum()) \
                if (o.pid.to_numpy() == r.pid.to_numpy()).all() else len(r)
        tmp = OUT / (Path(s).stem + ".tmp.parquet")
        r.to_parquet(tmp, index=False)
        tmp.replace(OUT / name)
        n_px += len(r)
    dt = time.time() - t
    print(f"{year}: {n_px:,} pixels in {dt:.0f}s ({dt / n_px * 1e6:.1f} us/pixel); pixels whose raw v8 differs from "
          f"the previous run: {mism}", flush=True)


for y in sys.argv[1:]:
    run(int(y))
