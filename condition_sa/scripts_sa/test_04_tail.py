#!/usr/bin/env python
"""Smoke-test the 04_condition.py tail (post-scoring) + 05/06/07/08 on synthetic
scores, at REAL scale (all 2,821 SA stands x 9 years, all ~2.03M real pixels),
so a structural bug (KeyError/AttributeError from a Norway-specific column or
assumption) is caught in seconds instead of after another 136-minute re-run of
the real kNN scoring.

Does NOT touch any real output file: writes into a throwaway CONDITION_ROOT
copy of just the small metadata tables (polygons/membership/trajectory), with
synthetic (random but shape-correct) `condition.parquet` / `pixel_condition.parquet`
/ `threshold.json`, then imports and runs 05_validate.main(), 06_rasterize.main(),
07_package.main(), 08_report_data.main() against it.
"""
from __future__ import annotations

import importlib.util
import json
import shutil
import sys
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

REAL_ROOT = Path(r"C:/Users/geethen.singh/projects/postdoc2/code/condition_sa")
TEST_ROOT = Path(r"C:/Users/geethen.singh/projects/postdoc2/code/condition_sa/_tail_smoketest")
PIPELINE = REAL_ROOT / "pipeline"
SEED = 42


def setup_test_root():
    if TEST_ROOT.exists():
        shutil.rmtree(TEST_ROOT)
    (TEST_ROOT / "data").mkdir(parents=True)
    (TEST_ROOT / "outputs" / "data").mkdir(parents=True)
    (TEST_ROOT / "outputs" / "tif").mkdir(parents=True)
    (TEST_ROOT / "outputs" / "figures").mkdir(parents=True)
    (TEST_ROOT / "outputs" / "report").mkdir(parents=True)

    real_data = REAL_ROOT / "outputs" / "data"
    dst_data = TEST_ROOT / "outputs" / "data"
    # Real, small, unchanged-by-this-test metadata tables the tail steps read.
    for name in ["polygons.parquet", "polygons_geo.parquet", "pixel_polygons.parquet",
                "trajectory.parquet", "trajectory_pixels.parquet", "pixel_sites.parquet",
                "pixel_roles.parquet"]:
        shutil.copy(real_data / name, dst_data / name)


def make_synthetic_scores():
    polygons = pd.read_parquet(TEST_ROOT / "outputs" / "data" / "polygons.parquet")
    membership = pd.read_parquet(TEST_ROOT / "outputs" / "data" / "pixel_polygons.parquet")
    years = list(range(2017, 2026))
    rng = np.random.default_rng(SEED)

    poly_ids = polygons["poly_id"].to_numpy()
    n_poly, n_year = len(poly_ids), len(years)
    stand_rows = {
        "poly_id": np.repeat(poly_ids, n_year),
        "forest_type": "bio30",
        "year": np.tile(years, n_poly),
        "n_pixels": rng.integers(1, 5000, n_poly * n_year),
        "n_bad": rng.integers(50, 400, n_poly * n_year),
    }
    for scope in ("local", "global"):
        dor = rng.uniform(0.3, 0.7, n_poly * n_year).astype("float32")
        half = rng.uniform(0.01, 0.05, n_poly * n_year)
        stand_rows[f"dor_{scope}"] = dor
        stand_rows[f"ci_lo_{scope}"] = dor - half
        stand_rows[f"ci_hi_{scope}"] = dor + half
        stand_rows[f"n_good_{scope}"] = rng.integers(10, 2000, n_poly * n_year)
        stand_rows[f"n_donors_{scope}"] = rng.integers(1, 32, n_poly * n_year)
        stand_rows[f"n_clusters_{scope}"] = rng.integers(1, 32, n_poly * n_year)
    stands = pd.DataFrame(stand_rows)

    # pixel table: real (pixel_id, poly_id, edge_m) membership x all 9 years,
    # so the edge_m merge in 04 and the interior/edge logic in 05/06/07 see
    # real data, just with random scores.
    mem = membership[["pixel_id", "poly_id"]].drop_duplicates()
    rep = mem.loc[mem.index.repeat(n_year)].reset_index(drop=True)
    rep["year"] = np.tile(years, len(mem))
    n = len(rep)
    pix_rows = {"poly_id": rep["poly_id"].to_numpy(), "year": rep["year"].to_numpy(),
               "pixel_id": rep["pixel_id"].to_numpy()}
    for scope in ("local", "global"):
        pix_rows[f"dor_{scope}"] = rng.uniform(0.3, 0.7, n).astype("float32")
        pix_rows[f"m_good_{scope}"] = rng.uniform(0.1, 0.9, n).astype("float32")
    pix_rows["m_bad"] = rng.uniform(0.1, 0.9, n).astype("float32")
    pix = pd.DataFrame(pix_rows)
    return polygons, membership, stands, pix


def run_04_tail(polygons, membership, stands, pix):
    """Re-execute exactly 04_condition.py's post-scoring block (lines ~515 on)."""
    sys.path.insert(0, str(PIPELINE / "src"))
    import os
    os.environ["CONDITION_ROOT"] = str(TEST_ROOT)
    for mod in list(sys.modules):
        if mod.startswith("condition"):
            del sys.modules[mod]
    from condition.blocks import INTERIOR_M_DEFAULT
    from condition.score import (calibrate_threshold_blocked, classify_condition,
                                 summarise_pixels, threshold_interval_blocked)

    blocks = polygons.set_index("poly_id")["block"]
    SCOPES = ("local", "global")

    lab = polygons.loc[polygons["ref_role"].isin(["good", "bad"]),
                       ["poly_id", "ref_role", "survey_year"]]
    at_survey = stands[["poly_id", "year", *[f"dor_{s}" for s in SCOPES]]].merge(
        lab, on="poly_id", how="inner")
    at_survey = at_survey[at_survey["year"] == at_survey["survey_year"]]
    at_survey = at_survey.assign(block=at_survey["poly_id"].map(blocks))
    cal = {}
    for scope in SCOPES:
        c = calibrate_threshold_blocked(
            at_survey[f"dor_{scope}"], at_survey["ref_role"], at_survey["block"])
        c["interval"] = threshold_interval_blocked(
            at_survey[f"dor_{scope}"], at_survey["ref_role"], at_survey["block"],
            n_boot=50, seed=SEED)
        cal[scope] = c
    cal["n_calibration_stands"] = int(len(at_survey))
    print(f"  calibration ok: {cal['n_calibration_stands']} stands, "
          f"J_local={cal['local']['youden_j']:.3f} J_global={cal['global']['youden_j']:.3f}")
    (TEST_ROOT / "outputs" / "data" / "threshold.json").write_text(json.dumps(cal, indent=2))

    def _threshold_for(block, c):
        by = c.get("by_block")
        if not by:
            return np.full(len(block), c["threshold"], dtype=float)
        return block.astype(str).map(by).fillna(c["threshold"]).to_numpy(dtype=float)

    def _thr_se_for(block, c):
        iv = c.get("interval")
        if not iv:
            return np.full(len(block), np.nan, dtype=float)
        by = {k: v["se"] for k, v in iv["by_block"].items()}
        fallback = float(iv["pooled"].get("se", np.nan))
        return block.astype(str).map(by).fillna(fallback).to_numpy(dtype=float)

    stands["block"] = stands["poly_id"].map(blocks)
    for scope in SCOPES:
        thr = _threshold_for(stands["block"], cal[scope])
        stands[f"threshold_{scope}"] = thr
        stands[f"condition_{scope}"] = [
            classify_condition({"dor": d, "ci_lo": lo, "ci_hi": hi}, t)
            for d, lo, hi, t in zip(stands[f"dor_{scope}"], stands[f"ci_lo_{scope}"],
                                    stands[f"ci_hi_{scope}"], thr)]
        stands[f"threshold_se_{scope}"] = _thr_se_for(stands["block"], cal[scope])
        summ = summarise_pixels(pix, f"dor_{scope}")
        stands = stands.merge(summ, on=["poly_id", "year"], how="left")
        thr_by_poly = dict(zip(stands["poly_id"], thr))
        pix_thr = pix["poly_id"].map(thr_by_poly)
        below = (pix[f"dor_{scope}"] < pix_thr)
        fp = (below.groupby([pix["poly_id"], pix["year"]]).mean()
              .rename(f"dor_{scope}_frac_poor").reset_index())
        stands = stands.merge(fp, on=["poly_id", "year"], how="left")

    _meta_cols = [c for c in ("poly_id", "forest_type", "layer", "tilstand", "ref_role",
                              "survey_year", "area_ha", "naturtype")
                 if c in polygons.columns]
    meta = polygons[_meta_cols]
    stands = stands.merge(meta.drop(columns="forest_type"), on="poly_id", how="left")
    stands["label_age"] = stands["year"] - stands["survey_year"]
    pix = pix.merge(meta[["poly_id", "forest_type", "ref_role", "survey_year"]],
                    on="poly_id", how="left")
    pix["label_age"] = pix["year"] - pix["survey_year"]
    if "edge_m" in membership.columns:
        pix = pix.merge(membership[["pixel_id", "poly_id", "edge_m"]],
                        on=["pixel_id", "poly_id"], how="left")
        pix["interior"] = pix["edge_m"] >= INTERIOR_M_DEFAULT

    pix.to_parquet(TEST_ROOT / "outputs" / "data" / "pixel_condition.parquet",
                   index=False, compression="zstd")
    stands.to_parquet(TEST_ROOT / "outputs" / "data" / "condition.parquet", index=False)
    print("  04 tail ok: wrote synthetic condition.parquet / pixel_condition.parquet")
    return stands, pix


def run_script(name: str, args: list[str]):
    """Run a scripts/NN_xxx.py's main() against TEST_ROOT."""
    import os
    os.environ["CONDITION_ROOT"] = str(TEST_ROOT)
    os.environ["FORESTS_KARTLEGGING_GPKG"] = str(
        REAL_ROOT / "data" / "sa_stands.gpkg")
    sys.path.insert(0, str(PIPELINE / "scripts"))
    for mod in list(sys.modules):
        if mod.startswith("condition") or mod in ("_paths",):
            del sys.modules[mod]
    spec = importlib.util.spec_from_file_location(name, PIPELINE / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    old_argv = sys.argv
    sys.argv = [name, *args]
    try:
        spec.loader.exec_module(mod)
        mod.main()
        print(f"  {name}.py ok")
        return True
    except SystemExit as e:
        print(f"  {name}.py exited: {e}")
        return e.code in (0, None)
    except Exception:
        print(f"  {name}.py FAILED:")
        traceback.print_exc()
        return False
    finally:
        sys.argv = old_argv


def main():
    print("setting up throwaway test root...")
    setup_test_root()
    print("building synthetic scores at real scale...")
    polygons, membership, stands, pix = make_synthetic_scores()
    print(f"  {len(stands):,} synthetic stand-years, {len(pix):,} synthetic pixel-years")

    print("\n-- 04 tail --")
    run_04_tail(polygons, membership, stands, pix)

    ok = True
    print("\n-- 05_validate --")
    ok &= run_script("05_validate", [])
    print("\n-- 06_rasterize --")
    ok &= run_script("06_rasterize", [])
    print("\n-- 07_package --")
    ok &= run_script("07_package", [])
    print("\n-- 08_report_data --")
    ok &= run_script("08_report_data", [])

    print(f"\n{'ALL TAIL STEPS OK' if ok else 'SOME TAIL STEPS FAILED -- see above'}")
    shutil.rmtree(TEST_ROOT, ignore_errors=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
