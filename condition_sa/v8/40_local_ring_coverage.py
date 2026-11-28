"""How far must a local reference ring reach? Coverage check for the local-ring v8 (paper, 2026-10-18).

Design (user, 2026-10-18): stable naturals and converted land (cropland + built-up) are taken from a ring
3-8 km around each abandoned pixel, widened in steps until it holds >= 100 of each, up to 50 km, within the
pixel's bioregion; adjacent-bioregion naturals and NIAPS points stay national as in deployed v8.

The ring is set per 1 km cell of abandoned pixels (centre of the cell), so all pixels of a cell share one
reference set; the 3 km exclusion is still applied per pixel when scoring. This script only counts
references: for every cell, the smallest outer radius that meets the minimum, and the share of abandoned
pixels covered at each radius, per bioregion.

Output: results/local_ring_coverage.parquet (cell, bioregion_id, n_px, r_km), results/local_ring_coverage.json
Run: pixi run python v8/40_local_ring_coverage.py
"""
import json

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

import deploy
import lib

INNER, STEPS, MIN_REF, CELL = 3.0, (8, 10, 12, 16, 20, 25, 30, 40, 50), 100, 1000.0


def pools(N):
    """Per bioregion: (stable-natural xy, converted xy), with the deployed 2% cropland iav cut."""
    out = {}
    for b, d in N.groupby("bioregion_id"):
        crop = (d.role == "bad") & d.cultivated_test.astype(bool)
        if crop.sum() < 40:
            continue
        cut = np.nanquantile(d.loc[crop, "iav"], deploy.CUT)
        st = d[(d.role == "good") & (d.iav <= cut)]
        out[int(b)] = (st[["x", "y"]].to_numpy(), d.loc[d.role == "bad", ["x", "y"]].to_numpy())
    return out


def ring_counts(tree, c, r_km):
    """References with INNER < distance <= r_km of each centre."""
    return (np.array([len(i) for i in tree.query_ball_point(c, r_km * 1e3)])
            - np.array([len(i) for i in tree.query_ball_point(c, INNER * 1e3)]))


def main():
    N = pd.read_parquet(lib.HERE / "data" / "national_points_v3.parquet",
                        columns=["role", "bioregion_id", "x", "y", "cultivated_test", "iav"])
    P = pools(N)
    px = pd.read_parquet(lib.HERE.parent / "national" / "data" / "aef" / "abandoned" / "points.parquet",
                         columns=["x", "y", "bioregion_id"])
    px["cx"], px["cy"] = np.floor(px.x / CELL).astype(np.int64), np.floor(px.y / CELL).astype(np.int64)
    C = px.groupby(["bioregion_id", "cx", "cy"]).size().rename("n_px").reset_index()
    C["r_km"] = np.nan
    for b, d in C.groupby("bioregion_id"):
        if int(b) not in P:
            continue
        cen = np.c_[(d.cx + 0.5) * CELL, (d.cy + 0.5) * CELL]
        tg, tc = cKDTree(P[int(b)][0]), cKDTree(P[int(b)][1])
        r = np.full(len(d), np.nan)
        todo = np.ones(len(d), bool)
        for R in STEPS:
            i = np.flatnonzero(todo)
            if not len(i):
                break
            ok = (ring_counts(tg, cen[i], R) >= MIN_REF) & (ring_counts(tc, cen[i], R) >= MIN_REF)
            r[i[ok]] = R
            todo[i[ok]] = False
        C.loc[d.index, "r_km"] = r
    C.to_parquet(lib.HERE / "results" / "local_ring_coverage.parquet", index=False)
    tot = C.n_px.sum()
    share = {f"<= {R} km": float(C.loc[C.r_km <= R, "n_px"].sum() / tot) for R in STEPS}
    rep = C[~C.bioregion_id.isin(list(deploy.SKIP))]
    per_b = (C.assign(cov=C.r_km.notna() * C.n_px).groupby("bioregion_id")
             .agg(n_px=("n_px", "sum"), covered=("cov", "sum"), median_r_km=("r_km", "median")))
    per_b["share"] = per_b.covered / per_b.n_px
    out = {"cells": int(len(C)), "pixels": int(tot), "share_pixels_covered_by_radius": share,
           "share_pixels_covered_in_deployed_reported_bioregions": float(rep.r_km.notna().mul(rep.n_px).sum() / rep.n_px.sum()),
           "per_bioregion": per_b.reset_index().to_dict(orient="records")}
    (lib.HERE / "results" / "local_ring_coverage.json").write_text(json.dumps(out, indent=1, default=float))
    print(json.dumps({k: v for k, v in out.items() if k != "per_bioregion"}, indent=1))
    print(per_b.sort_values("share").to_string())


if __name__ == "__main__":
    main()
