"""Draws round-2 candidates from the rasters, for bioregions whose candidate pool is used up.

The candidate pool (notebook FSCS points and ref_samples) has no more natural points in some bioregions. This script
builds new candidates straight from the rasters on a regular grid (default 8 x 30 m = 240 m) inside the target
bioregions. The role rules are those of workflow/inputs/sample_points.py, except that the model-derived `natural` flag
does not exist for new locations:

  unlabelled = sec_nat_1990rc == 10 (old field)
  good       = SANLC 2022 class 1 and not an old field   (sample_points.py also needs natural == 1)
  bad        = SANLC class 4 (built-up) or 5 (cropland) and not an old field; cultivated_test = class 5

New points get source = "raster_sanlc1", so the difference is visible downstream.
The scripts natural_criteria_grid.py and natural_criteria_apply.py (workflow/inputs/) later apply the natural-land
criteria to them. Block choice mirrors workflow/inputs/sample_round_plan.py: real AEF blocks in a GRTS-type
spatially balanced order. Blocks are added until the bioregion has enough natural points for at least 500 stable
natural points at its measured kept share (with a x1.3 margin), at least 500 cropland and at least 200 old-field
points, or until its blocks run out. Every grid point of the target bioregion inside a chosen block is extracted,
because the block is read anyway.

Inputs:  data/external/{bioregions_30m,nlc2022_7class,sec_nat_1990rc}.tif, data/points/national_points_v2.parquet,
         results/crossval_bioregions_v2.parquet, data/extracted/aef/sample2/ledger.parquet
Outputs: data/extracted/aef/sample2/points_planned_r2.parquet, ledger_r2.parquet, plan_summary_r2.csv, plan_r2.json
Run:     pixi run python workflow/inputs/sample_round_raster_candidates.py
"""
from __future__ import annotations

import paths
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from pyproj import Transformer

OUT = paths.EXTRACTED / "aef" / "sample2"
BIO = paths.EXTERNAL / "bioregions_30m.tif"
NLC = paths.EXTERNAL / "nlc2022_7class.tif"
SEC = paths.EXTERNAL / "sec_nat_1990rc.tif"
TARGETS = [15, 23, 68, 73, 76, 77]
STRIDE = 8
STABLE_T, CROP_T, ABAND_T, MARGIN = 500, 500, 200, 1.3

plan = paths.load_script("inputs/sample_round_plan.py", "plan")


def sample_strips(path: Path, lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Nearest-cell value at lon/lat, reading the raster in full-width row strips (nodata -> -1)."""
    out = np.full(len(lon), -1, np.int32)
    with rasterio.open(path) as r:
        x, y = Transformer.from_crs("EPSG:4326", r.crs, always_xy=True).transform(lon, lat)
        rows, cols = rasterio.transform.rowcol(r.transform, x, y)
        rows, cols = np.asarray(rows), np.asarray(cols)
        ok = (rows >= 0) & (rows < r.height) & (cols >= 0) & (cols < r.width)
        S = 512
        strip = np.where(ok, rows // S, -1)
        for s in np.unique(strip[ok]):
            m = np.flatnonzero(strip == s)
            r0 = int(s) * S
            h = min(S, r.height - r0)
            band = r.read(1, window=((r0, r0 + h), (0, r.width)))
            v = band[rows[m] - r0, cols[m]].astype(np.int32)
            if r.nodata is not None:
                v[v == int(r.nodata)] = -1
            out[m] = v
    return out


def grid_points(targets: list[int]) -> pd.DataFrame:
    with rasterio.open(BIO) as r:
        h, w = r.height // STRIDE, r.width // STRIDE
        B = r.read(1, out_shape=(h, w), resampling=rasterio.enums.Resampling.nearest)
        tf = r.transform * r.transform.scale(r.width / w, r.height / h)
        crs = r.crs
    rr, cc = np.nonzero(np.isin(B, targets))
    bio = B[rr, cc].astype(int)
    xs, ys = tf * (cc + 0.5, rr + 0.5)
    lon, lat = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform(np.asarray(xs), np.asarray(ys))
    ALB = ("+proj=aea +lat_0=0 +lon_0=25 +lat_1=-24 +lat_2=-33 +x_0=0 +y_0=0 +datum=WGS84 +units=m +no_defs")
    x, y = Transformer.from_crs("EPSG:4326", ALB, always_xy=True).transform(lon, lat)
    return pd.DataFrame({"bioregion_id": bio, "lon": lon, "lat": lat, "x": np.asarray(x), "y": np.asarray(y)})


def main() -> None:
    print("grid ...", flush=True)
    G = grid_points(TARGETS)
    print(f"{len(G):,} grid points in {TARGETS}; sampling NLC / sec_nat ...", flush=True)
    G["sanlc"] = sample_strips(NLC, G["lon"].to_numpy(), G["lat"].to_numpy())
    G["secnat"] = sample_strips(SEC, G["lon"].to_numpy(), G["lat"].to_numpy())
    ab = G["secnat"] == 10
    role = np.full(len(G), "other", dtype=object)
    role[ab] = "unlabelled"
    role[~ab & (G["sanlc"] == 1)] = "good"
    role[~ab & G["sanlc"].isin([4, 5])] = "bad"
    G["role"] = role
    G["cultivated_test"] = (G["role"] == "bad") & (G["sanlc"] == 5)
    G = G[G["role"] != "other"].reset_index(drop=True)
    G["pid"] = ["ras_" + str(i) for i in range(len(G))]
    rb = plan.real_blocks(G["lon"].to_numpy(), G["lat"].to_numpy())
    G["block_key"] = rb["block_key"].to_numpy()
    G = G[G["block_key"].notna()].reset_index(drop=True)
    print(G.groupby(["bioregion_id", "role"]).size().unstack().fillna(0).astype(int).to_string(), flush=True)

    # current state (original sample + round 1) and the measured kept share of natural points per bioregion
    cur = pd.read_parquet(paths.POINTS / "national_points_v2.parquet",
                          columns=["pid", "role", "bioregion_id", "cultivated_test"])
    dep = pd.read_parquet(paths.RESULTS / "crossval_bioregions_v2.parquet")
    kept = dep[dep["rule"] == "dor_floor"].set_index("region")["kept_share"].to_dict()
    done_blocks = set(pd.read_parquet(OUT / "ledger.parquet")["block_key"])    # info only
    ledger, rows = [], []
    for b in TARGETS:
        rng = np.random.default_rng([43, 2, b])
        c = cur[cur["bioregion_id"] == b]
        kb = float(kept.get(str(b), 0.3))
        have = {"nat": int((c.role == "good").sum()), "crop": int(((c.role == "bad") & c.cultivated_test).sum()),
                "ab": int((c.role == "unlabelled").sum())}
        need_nat = int(np.ceil(STABLE_T / max(kb, 1e-3) * MARGIN))
        g = G[(G["bioregion_id"] == b)]
        # blocks read in earlier rounds are usable again: their dense grid points were never extracted
        # (the block has to be read once more, same cost as a new block), so no block is excluded
        cand = g
        bl = cand.groupby("block_key").agg(x=("x", "mean"), y=("y", "mean"),
                                           nat=("role", lambda s: int((s == "good").sum())),
                                           crop=("cultivated_test", "sum"),
                                           ab=("role", lambda s: int((s == "unlabelled").sum())))
        bl = bl[bl["nat"] > 0]
        order = plan.grts_order(bl[["x", "y"]].to_numpy(), rng) if len(bl) else np.array([], int)
        s = dict(have)
        added = 0
        for i in order:
            if s["nat"] >= need_nat and s["crop"] >= CROP_T and s["ab"] >= ABAND_T:
                break
            k = bl.index[i]
            r = bl.iloc[i]
            s["nat"] += int(r["nat"]); s["crop"] += int(r["crop"]); s["ab"] += int(r["ab"])
            ledger.append({"block_key": k, "drawn_for_bioregion": b, "phase": "R", "grts_rank": int(added),
                           "round": 2, "seed": 43, "status": "planned"})
            added += 1
        reasons = []
        if s["nat"] < need_nat: reasons.append(f"natural grid exhausted: {s['nat']} < {need_nat}")
        if s["crop"] < CROP_T: reasons.append(f"cropland {s['crop']} < {CROP_T}")
        if s["ab"] < ABAND_T: reasons.append(f"abandoned {s['ab']} < {ABAND_T}")
        rows.append({"bioregion": b, "kept_measured": round(kb, 3), "need_nat": need_nat, "have_nat": have["nat"],
                     "frame_nat_new": int((g.role == "good").sum()), "blocks_added": added,
                     "after_nat": s["nat"], "after_crop": s["crop"], "after_ab": s["ab"],
                     "stable_est": int(s["nat"] * kb), "targets_met": not reasons, "reason": "; ".join(reasons)})
        print(rows[-1], flush=True)
    L = pd.DataFrame(ledger)
    pts = G[G["block_key"].isin(set(L["block_key"]))]
    # only the bioregion that drew each block contributes grid points from it
    pts = pts.merge(L[["block_key", "drawn_for_bioregion"]].drop_duplicates("block_key"), on="block_key")
    pts = pts[pts["bioregion_id"] == pts["drawn_for_bioregion"]]
    pts = pts[["pid", "lon", "lat", "x", "y", "block_key", "role", "bioregion_id", "cultivated_test", "sanlc"]].reset_index(drop=True)
    pts["kind"] = "national"
    pts["source"] = "raster_sanlc1"
    L.to_parquet(OUT / "ledger_r2.parquet", index=False)
    pts.to_parquet(OUT / "points_planned_r2.parquet", index=False)
    pd.DataFrame(rows).to_csv(OUT / "plan_summary_r2.csv", index=False)
    info = {"round": 2, "new_blocks": len(L), "new_points": len(pts), "points_by_role": pts["role"].value_counts().to_dict(),
            "est_hours_9_years_at_1p2_blocks_per_min": round(len(L) / 1.2 / 60 * 9 / 9, 1)}
    (OUT / "plan_r2.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
