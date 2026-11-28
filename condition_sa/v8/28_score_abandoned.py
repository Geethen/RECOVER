"""Deployed v8 condition score for every abandoned pixel (national/15_extract_abandoned.py shards)
and, as controls, for every v3 national sample point (natural, cropland, built-up, abandoned).

One model per (bioregion, year) from `deploy.py`; a pixel is scored with its own bioregion's model.
Bioregions without a model (gate) give NaN; bioregions on deploy.SKIP are scored but carry
`skip_reason` and are left out of the reported results (V8_SUMMARY.md section 3).
Per extraction shard <year>_<cell>.parquet -> v8/results/abandoned/<year>_<cell>.parquet
(pid, bioregion_id, dor, dor_conv, dor_adj, dor_niaps, m_good); finished shards are skipped, so it can be
re-run while the extraction is still going. Controls -> v8/results/national_scored_<year>.parquet.
Run: pixi run python v8/28_score_abandoned.py 2025 [2022]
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
OUT = lib.HERE / "results" / "abandoned"
OUT.mkdir(parents=True, exist_ok=True)
t0 = time.time()


def models_for(year):
    N = deploy.national(year)
    oth_u = deploy.unit_rows(N[EMB].to_numpy(np.float32))
    models, why = {}, {}
    for b in sorted(N["bioregion_id"].dropna().unique().astype(int)):
        m = deploy.build(N, b, year, oth_u=oth_u)
        if isinstance(m, str):
            why[b] = m
        else:
            models[b] = m
    print(f"{year}: {len(models)} models, {len(why)} bioregions without one ({time.time() - t0:.0f}s)", flush=True)
    return N, models, why


def score_frame(models, df, X):
    """dor + parts for rows of `df` (bioregion_id, x, y) with embeddings X, per bioregion model."""
    out = pd.DataFrame({"dor": np.nan, "dor_conv": np.nan, "dor_adj": np.nan, "dor_niaps": np.nan,
                        "m_good": np.nan}, index=df.index, dtype=np.float32)
    b_all = df["bioregion_id"].to_numpy()
    ok = np.isfinite(X).all(1)
    for b in np.unique(b_all):
        if int(b) not in models:
            continue
        i = np.flatnonzero((b_all == b) & ok)
        if not len(i):
            continue
        dor, terms, mG = deploy.score(models[int(b)], X[i], df[["x", "y"]].to_numpy()[i], parts=True)
        out.iloc[i, 0] = dor
        for t, v in terms.items():
            out.iloc[i, out.columns.get_loc(f"dor_{t}")] = v
        out.iloc[i, 4] = mG
    return out


def main(year):
    N, models, why = models_for(year)
    info = {int(b): m.info for b, m in models.items()}
    (OUT / f"models_{year}.json").write_text(json.dumps({"models": info, "no_model": {int(k): v for k, v in why.items()}},
                                                         indent=1, default=int))
    # controls: every national sample point, scored like a pixel (3 km exclusion removes itself)
    cf = lib.HERE / "results" / f"national_scored_{year}.parquet"
    if not cf.exists():
        sc = score_frame(models, N, N[EMB].to_numpy(np.float32))
        pd.concat([N[["pid", "role", "bioregion_id", "x", "y", "cultivated_test", "niaps_frac3"]], sc], axis=1).to_parquet(cf, index=False)
        print(f"controls scored: {len(N):,} points ({time.time() - t0:.0f}s)", flush=True)
    pts = pd.read_parquet(AEF / "points.parquet", columns=["pid", "x", "y", "bioregion_id"]).set_index("pid")
    shards = sorted(glob.glob(str(AEF / f"{year}_*.parquet")))
    shards = [s for s in shards if not s.endswith(".tmp.parquet")]
    todo = [s for s in shards if not (OUT / Path(s).name).exists()]
    print(f"{year}: {len(shards)} shards extracted, {len(todo)} to score", flush=True)
    for k, s in enumerate(todo):
        t = time.time()
        e = pd.read_parquet(s)
        df = pts.loc[e["pid"].to_numpy()].reset_index()
        sc = score_frame(models, df, e[EMB].to_numpy(np.float32))
        r = pd.concat([df[["pid", "bioregion_id"]], sc], axis=1)
        tmp = OUT / (Path(s).stem + ".tmp.parquet")
        r.to_parquet(tmp, index=False)
        tmp.replace(OUT / Path(s).name)
        print(f"[{k + 1}/{len(todo)}] {Path(s).name}: {len(r):,} px, scored {r['dor'].notna().mean():.0%}, "
              f"{time.time() - t:.0f}s", flush=True)


if __name__ == "__main__":
    for y in sys.argv[1:]:
        main(int(y))
    print(f"done in {time.time() - t0:.0f}s")
