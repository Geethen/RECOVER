#!/usr/bin/env python
"""Step 3b -- knndm cross-validation folds for the labelled stands.

Every number this pipeline reports as held out -- the threshold each labelled
stand is classified by, the intervals on AUC, sensitivity and specificity --
needs a rule for what a labelled stand is held out FROM. The 5 km spatial
blocks were that rule, and over the SA pilot they collapse: one block holds all
400 cultivated stands and 374 of the 375 abandoned fields (CHANGES_SA.md §5).

knndm replaces them (`condition/folds.py`). The labelled stands (good + bad)
are dealt into k folds such that each held-out stand's distance to the nearest
training stand matches the distance from a stand being PREDICTED -- an
unlabelled or holdout stand -- to its nearest labelled stand. The folds are
geographic (stand centroids in the working CRS); the same matching on the
stands' mean embeddings is run as a diagnostic of feature-space extrapolation
and reported, not used.

Output: `outputs/data/cv_folds.parquet` (poly_id, ref_role, cv_fold; NA for
stands that are predicted rather than labelled) and `cv_folds.json` (W, q, the
clustering used, and the feature-space diagnostic).

Run:  pixi run step03b
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _paths  # noqa: F401

import argparse
import json

import duckdb
import geopandas as gpd
import numpy as np
import pandas as pd

from condition.folds import KNNDM_K, KNNDM_SEED, knndm_folds, stand_folds
from condition.paths import (
    BANDS,
    CV_FOLDS,
    CV_FOLDS_JSON,
    OUT_DATA,
    PIXEL_POLYGONS,
    PIXELS,
    POLYGONS,
)
from condition.refs import survey_year

LABELLED = ("good", "bad")


def stand_embeddings(polygons: pd.DataFrame) -> pd.DataFrame:
    """Each stand's mean embedding in its survey year (latest year if it has none).

    A labelled stand is described by the year its label was assigned; a stand
    without a survey year by the most recent embedding, which is the state the
    deliverable reports. Done in DuckDB: the pixel table is ~18 M rows x 64.
    """
    yrs = polygons[["poly_id"]].assign(year=survey_year(polygons).astype("float"))
    con = duckdb.connect()
    con.execute("SET enable_progress_bar=false")
    con.register("yrs", yrs)
    latest = con.execute(f"SELECT max(year) FROM '{PIXELS.as_posix()}'").fetchone()[0]
    cols = ", ".join(f"avg(x.{b}) AS {b}" for b in BANDS)
    return con.execute(f"""
        SELECT m.poly_id, {cols}
        FROM '{PIXEL_POLYGONS.as_posix()}' m
        JOIN yrs y USING (poly_id)
        JOIN '{PIXELS.as_posix()}' x
          ON x.pixel_id = m.pixel_id AND x.year = coalesce(y.year, {latest})
        GROUP BY 1""").df()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--k", type=int, default=KNNDM_K)
    ap.add_argument("--seed", type=int, default=KNNDM_SEED,
                    help="= set.seed(seed) before CAST::knndm in R")
    ap.add_argument("--no-feature-diagnostic", action="store_true")
    args = ap.parse_args()

    polygons = pd.read_parquet(POLYGONS)
    geo = gpd.read_parquet(OUT_DATA / "polygons_geo.parquet")
    cent = pd.DataFrame({"poly_id": geo["poly_id"], "cx": geo.geometry.centroid.x,
                         "cy": geo.geometry.centroid.y})
    lab = polygons.loc[polygons["ref_role"].isin(LABELLED), "poly_id"]
    pred = polygons.loc[~polygons["ref_role"].isin(LABELLED), "poly_id"]
    print(f"{len(lab):,} labelled stands (training), {len(pred):,} predicted "
          f"stands (the distances the folds must match)")

    folds, res = stand_folds(cent, lab, pred, k=args.k, seed=args.seed)
    out = polygons[["poly_id", "ref_role"]].copy()
    out["cv_fold"] = out["poly_id"].map(folds).astype("Int64")
    out.to_parquet(CV_FOLDS, index=False)
    print(f"geographic knndm: W={res.W:.2f}, {res.q} clusters dealt into "
          f"{res.k} folds ({res.method}, {res.clustering})")
    print(pd.crosstab(out["cv_fold"], out["ref_role"]).to_string())
    for m in res.messages:
        print(f"  ! {m}")
    if out.loc[out["cv_fold"].notna()].groupby("cv_fold")["ref_role"].nunique().min() < 2:
        print("  ! a fold holds one class only: its stands cannot be scored by "
              "a threshold fitted without them")

    report = {"geographic": res.summary()}
    if not args.no_feature_diagnostic:
        emb = stand_embeddings(polygons).set_index("poly_id")
        tr = emb.reindex(lab).dropna()
        pr = emb.reindex(pred).dropna()
        fr = knndm_folds(tr[list(BANDS)].to_numpy(), pr[list(BANDS)].to_numpy(),
                         k=args.k, seed=args.seed, space="feature")
        report["feature_diagnostic"] = fr.summary()
        print(f"feature-space diagnostic: W={fr.W:.3f}, {fr.q} clusters of "
              f"{fr.n_train} stands"
              + ("  -- ~ random CV: no embedding-space extrapolation to guard"
                 if isinstance(fr.q, (int, np.integer)) and fr.q >= 0.9 * fr.n_train
                 else ""))
    CV_FOLDS_JSON.write_text(json.dumps(report, indent=2))
    print(f"-> {CV_FOLDS.name}, {CV_FOLDS_JSON.name}")


if __name__ == "__main__":
    main()
